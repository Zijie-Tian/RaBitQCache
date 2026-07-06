# RaBitQCache 代码设计总结

来源：整理自已忽略的临时研究产物 `outputs/rabitqcache-code-design-brief.md` 与 `outputs/rabitqcache-code-design-brief.provenance.md`。  
日期：2026-07-06  
范围：当前仓库 `~/Code/RaBitQCache` 与论文 <https://arxiv.org/pdf/2606.31519>。  
验证级别：源码静态阅读 + 轻量语法验证；未构建 vLLM、未运行 CUDA kernel benchmark、未下载模型或跑端到端推理。

## 1. 核心结论

RaBitQCache 在本仓库中分成两条实现线：

1. **根包 `rabitqcache/` 是算法参考/精度评估路径。**
   - 入口在 `rabitqcache/pyimpl/attention.py` 和 `rabitqcache/pyimpl/rabitq.py`。
   - 这一路径实现中心化、随机旋转、binary key index、alpha 修正、Top-p 选择和 lazy decode update。
   - 但 decode 阶段仍先计算完整精确 attention logits，再用 RaBitQ 生成 mask，最后用选中 token 的原始 K/V 做 exact attention。
   - 因此它能解释算法和精度，不证明系统带宽/延迟收益。

2. **`RabitQCache-Efficiency/vllm/` 是系统效率路径。**
   - 入口在 `RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq.py`。
   - 它接入 vLLM V1 attention backend、FlashInfer paged decode、自定义 CUDA scoring op、C++ Top-p mask、Triton key quantization、per-request/per-layer runtime state、异步 prefill 量化和 decode pending-token lazy update。
   - 这是当前 checkout 中最接近论文系统设计的实现，但仍有源码层面的偏差/风险需要单测或实际运行确认。

一句话：**RaBitQCache 不是直接压缩 full-precision KV cache，而是额外构建轻量检索索引，用近似 score 选 token，再对选中 token 做 exact attention。**

## 2. 论文设计到代码的映射

### 2.1 中心化与原始内积分解

论文将原始内积分解为：

$$
\langle q, k\rangle = \|q-c_q\|\,\|k-c_k\|\,\langle q_c,k_c\rangle + \langle q,c_k\rangle + \langle c_q,k\rangle - \langle c_q,c_k\rangle
$$

代码对应：

- Python 路径在 prefill 时为每层计算 `q_centroids`、`k_centroids` 和 `cq_dot_ck`（`rabitqcache/pyimpl/rabitq.py:61-96`）。
- key 量化保存 `K_norms`、`cq_dot_kr` 和 alpha-like `o_Kbar`（`rabitqcache/pyimpl/rabitq.py:122-159`）。
- decode 估计时用 `norms * corrected_score + qr_dot_ck + cq_dot_kr - cq_dot_ck` 还原原始 inner product（`rabitqcache/pyimpl/rabitq.py:269-282`）。
- vLLM 路径同样累计 prefill Q/K sums/counts，并在异步量化中生成 `centroid_q`、`centroid_k`、`cq_dot_ck`（`RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq.py:747-785`, `:887-897`, `:1039-1049`）。

设计含义：中心化不是普通归一化预处理；它把原始 logits 中可预计算的偏置项拆出去，使 binary estimator 只估计 centered normalized 部分。

### 2.2 随机正交旋转与 binary key index

论文 prefill 阶段对 centered normalized key 乘随机正交矩阵，取 sign 得到二值 code。

代码对应：

- Python 路径用 QR 分解生成每层 `rotation_matrices[layer_id]`，`rotation()` / `inv_rotation()` 分别做 `x @ P` / `x @ P.T`（`rabitqcache/pyimpl/rabitq.py:51-83`）。
- Python `Xbarb = (Krc_rotated > 0).to(torch.int8)`，保存为未压缩 0/1 张量（`rabitqcache/pyimpl/rabitq.py:136-155`）。
- vLLM 路径可加载预生成 `rabitq_rotation_{num_kv_heads}h_{head_size}d.pt`，也可 seed=42 运行时 QR 生成（`RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq.py:637-688`, `:788-837`）。
- vLLM `pack_binary_to_int32()` 将 `[N,H,D]` 的 0/1 bits 每 32 个打包进一个 `int32`（`RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq.py:109-126`）。

设计含义：论文中的“1-bit key index”只有在 vLLM 分支中才变成真正带宽友好的 packed binary；Python 分支主要用于算法阅读和精度验证。

### 2.3 Alpha 修正是 Top-p 可用的关键

论文用 per-key 修正因子 $\alpha = \langle \bar c, P^T k_c\rangle$ 校正 binary proxy，使估计 score 的数值尺度接近真实 centered cosine。

代码对应：

- Python 计算 `o_Kbar = (K * Kbar).sum(dim=-1)`，decode 时 `q_dot_k_unit = xbar_qbar / (o_Kbar + 1e-8)`（`rabitqcache/pyimpl/rabitq.py:142-148`, `:265-267`）。
- vLLM Triton key quantization 计算 `inner = <x_bar, rotated_normalized>` 并保存为 `k_bar_dot_k_gpu`（`RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq_ops.py:386-481`; `RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq.py:985-987`, `:1128-1134`）。
- CUDA score kernel 使用 `x_bar_dot_q / denom`，其中 `denom = k_bar_dot_k`，并对过小 denominator 做 clamp（`RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu:357-365`）。

设计含义：固定 Top-k 只需要排序，Top-p 需要 score 数值尺度可比。Alpha 修正、norm 和中心项保留下来，说明实现目标不是简单 Hamming/LSH 排序，而是近似真实 attention logits。

### 2.4 Query INT4 主要在 vLLM 路径实现

论文 Algorithm 2/A.3.2 在 decode 时把旋转后的 query 做 uniform INT4 量化，并用 binary×INT4 GEMV 估计 score。

代码对应：

- Python 参考实现没有 query INT4；它直接使用 rotated query float 值（`rabitqcache/pyimpl/rabitq.py:249-258`）。
- vLLM `_query_preprocess_impl()` 对 query center/normalize/GQA mean/rotation 后，按 `B_q` 做 uniform quantization，得到 `q_u: uint8`，并保存 `Delta_sq`、`v_l_sq`、`sum_q_u`、`q_norm`、`qr_dot_ck`（`RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq.py:43-90`）。
- 测试与性能脚本将 `rabitq_b_q` 设为 4（`RabitQCache-Efficiency/test/test_rabitq.py:91-98`; `RabitQCache-Efficiency/test/test_longbench_performance.py:120-125`）。

重要 caveat：当前 vLLM 活跃路径把 4-bit quantized value 存在 `uint8` lane 中；是“数值上 4-bit”，但不是“内存上两个 INT4 打包一个 byte”。

## 3. 两条实现线的数据流

### 3.1 Python/Transformers 参考路径

```text
benchmark/*/pred.py
  -> enable_sparse_attention(model, config)
  -> monkey-patched attention_forward
  -> prefill: RabitQState.train + quantize_initial_keys
  -> decode: full qK^T logits
  -> rabitq_selector builds mask
  -> exact masked attention over original K/V
```

关键文件：

- `rabitqcache/pyimpl/__init__.py`：导出 `enable_sparse_attention` 和 `reset_sparse_config`。
- `rabitqcache/pyimpl/attention.py`：monkey-patch HuggingFace attention；prefill 训练/建索引；decode 计算 full logits 后应用 selector/pruner mask。
- `rabitqcache/pyimpl/rabitq.py`：`RabitQState`、centroid、rotation、key quantization、score estimation、Top-p selector。
- `rabitqcache/pyimpl/rabitq_no_center.py`：no-center ablation。
- `rabitqcache/pyimpl/state.py`：selector/estimator/pruner enums 与预算统计。

注意：这条路径默认 `use_estimated_weights_in_attn=false`，最终 attention 使用 mask 后的精确 logits 和原始 V。

### 3.2 vLLM 效率路径

```text
LLM(... enable_rabitq=True, rabitq_b_q=4, rabitq_topp=...)
  -> CacheConfig validates RabitQ fields
  -> Attention layer selects RabitQAttentionBackend
  -> prefill: collect Q/K stats + normal FlashInfer prefill
  -> side CUDA stream quantizes key index
  -> decode: write new K/V to paged cache
  -> lazy quantize pending decode keys
  -> CUDA packed binary score op
  -> Top-k/Top-p token mask
  -> FlashInfer paged decode with token mask
```

关键文件：

- `RabitQCache-Efficiency/vllm/vllm/config/cache.py`：`enable_rabitq`、`rabitq_b_q`、`rabitq_topk`、`rabitq_topp` 配置和合法性检查。
- `RabitQCache-Efficiency/vllm/vllm/attention/layer.py`：启用 vLLM V1 时选择 RabitQ backend。
- `RabitQCache-Efficiency/vllm/vllm/v1/kv_cache_interface.py`：`RabitQAttentionSpec`。
- `RabitQCache-Efficiency/vllm/vllm/v1/worker/gpu_model_runner.py`：为 decoder layers 构造 RabitQ KV cache spec。
- `RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq.py`：主 backend，包含 runtime state、prefill/decode 调度、score 查询和 wrapper fallback。
- `RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq_ops.py`：Triton mask/key quantization/query preprocess helpers。
- `RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu`：CUDA score kernels 与 C++ Top-p mask op。
- `RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq_flashinfer_ops.py`：FlashInfer batch decode mask variant。

## 4. 关键设计取舍

### 4.1 不是 KV cache 压缩，而是 retrieval index

RaBitQCache 保留 full-precision K/V，额外维护 binary key index 和校正元数据。检索阶段用近似 score 选 token，真正 attention 对选中 token 仍读 full K/V。

这和 KIVI/PQCache 这类直接压缩 KV 值的方法不同。

### 4.2 Top-p 依赖数值近似，不只是排序近似

Top-p 的 threshold 是 probability mass。只有当 proxy score 能近似真实 logits 数值时，`softmax(score)` 的累计质量才有意义。代码保留 alpha denominator、key/query norm、centroid correction，是为了支持 adaptive Top-p，而不只是固定 Top-k。

### 4.3 Lazy update 兼顾性能与最近上下文质量

新 decode token 不立刻量化：

- Python 按 `quantize_interval` 批量量化新 token，并总是保留未量化 tail。
- vLLM 使用 `RabitQRuntimeState.batch_size=512` 累计 pending decode tokens，满批后再量化；pending tail 在 mask 中直接选中。

这减少小 batch kernel launch/量化开销，也让最近 token 保持 full-precision attention。

### 4.4 vLLM mask 简化了 head 维度

Python selector 更接近 per-head retrieval：mask 形状是 `[bs, num_heads, q_len, seq_len]`。

vLLM CUDA score kernel 对 head 取 max，输出 `{num_tokens, num_quantized}`，FlashInfer mask 也是按 token 查询 byte，不含 head 维度。这更像“任一 head 认为重要就保留 token”的 shared token mask，工程上更适合 FlashInfer paged decode，但不是论文公式逐 head Top-p 的字面形式。

## 5. 已识别风险与后续优先复查点

| 项 | 当前状态 | 风险 |
|---|---|---|
| Python 路径效率 | 明确不是效率路径；decode 先算完整 logits | 不能用 root benchmark 证明 memory bandwidth 降低。 |
| Query INT4 | vLLM 有，Python 无 | 论文系统性能 claim 依赖 vLLM 分支。 |
| `q_u` 存储 | 逻辑 4-bit，物理 `uint8` | query 侧并非 packed INT4；吞吐口径需确认。 |
| vLLM Top-p scaling | `scaled_scores = scores / sqrt(head_size)` 后 softmax 似乎仍用 `scores` | 可能偏离论文 `softmax(Sorig/sqrt(D))`。 |
| vLLM Top-p mask 形状 | C++ score 输出 2D，Python 注释/归约逻辑像 3D | 连续 `.any(dim=0).any(dim=0)` 可能把 mask 降成标量并广播，需单测确认。 |
| Python Top-p crossing token | `cumsum_probs <= top_p`，只强制最高概率 token | 可能不包含第一个跨过阈值的 token，实际 mass 低于 p。 |
| Async prefill | vLLM 是 prefill 后启动量化 stream 并和后续工作重叠 | 不完全等同论文图示的同层 dense attention 与量化并行。 |
| Warp/shared-memory score kernel | 存在但活跃路径使用 non-warp packed op | 论文中的最强 kernel 口径可能不是默认 backend 路径。 |
| Benchmark scripts | 默认/脚本路径和论文表格不完全一致 | 不能把 README/论文数字视作当前 checkout 一键复现结果。 |

建议后续最先写单测覆盖：

1. vLLM Top-p 分支是否应对 `scaled_scores` 做 softmax。
2. `top_p_mask` 输入/输出维度与 `_compute_quantized_topk_indices()` 的 reduction 是否匹配。
3. max-over-head shared token mask 是否是论文实验使用的设计。
4. `uint8 q_u` 与 packed INT4 之间的性能/内存差异。

## 6. 已做与未做验证

已做：

- 读取 arXiv PDF 文本；本地 `alpha` CLI 不存在，`alpha get 2606.31519` 失败。
- 静态阅读并交叉核对论文 claims 与代码路径。
- `python -m compileall rabitqcache` 通过。
- `python -m py_compile` 检查 vLLM RabitQ 三个关键 Python 文件通过。
- 清理了语法检查产生的 `__pycache__`。

未做：

- 未构建 `RabitQCache-Efficiency/vllm`。
- 未运行 CUDA custom op benchmark。
- 未下载模型、数据集或运行 LongBench/RULER/GSM8K。
- 未动态验证 Top-p shape/scaling 风险。

## 7. 维护建议

- 研究/调试算法时优先读 `rabitqcache/pyimpl/rabitq.py` 和 `rabitqcache/pyimpl/attention.py`。
- 研究系统性能时必须进入 `RabitQCache-Efficiency/vllm/`，特别是 `vllm/v1/attention/backends/rabitq.py`、`rabitq_ops.py`、`rabitq_flashinfer_ops.py` 和 `csrc/rabitq_int4_binary.cu`。
- 修改一条实现线时，不要假设另一条自动同步；必要时分别更新 reference path 与 vLLM backend。
- `outputs/` 只作为临时研究产物目录；需要保留的结论应整理进 `docs/`，并让 `outputs/` 保持 git ignored。
