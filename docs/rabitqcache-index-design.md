# RaBitQCache Index 设计与实现核验

日期：2026-07-15 · 基线：`900b366`（`tzj/rbc`） · 论文：<https://arxiv.org/abs/2606.31519>（ICML 2026, v1 2026-06-30）

与 `docs/rabitqcache-code-design-summary.md` 互补：那篇讲两条实现线的整体架构，本篇专讲 **index 设计**，并记录**已证实的缺陷**与**已验证的数学恒等式**。来源与完整证据链见 `outputs/rabitqcache-index-design-deep-research.{md,provenance.md}`。

## 1. Index 是什么

**「1-bit 旋转符号码 + 逐 key 标量修正因子 α」**，挂在完整 KV 之外的旁路索引（**不压缩 KV**）。

内积分解（Eq 2），把难点收缩到单位向量内积：

```
<q,k> = ||q-c_q||·||k-c_k||·<q_c,k_c> + <q,c_k> + <c_q,k> - <c_q,c_k>
        └──────────── 难项 ────────────┘  └──────── 可预计算 ────────┘
```

码本 = 单位超球内接超立方体的 2^D 个顶点，经随机正交 P 旋转。找最近码字化简为 `argmax_c <P^T k_c, c>`，因各分量绝对值相同 ⟹ **编码退化为取符号**：

- **① Binary Index** `C_b[i] = 1[(P^T k_c)_i > 0]`，D bit/token/head；码字 `c̄ = (2C_b − 1)/√D`（Eq 3）
- **② 修正因子** `α = <c̄, P^T k_c> = ‖P^T k_c‖₁/√D`，恒正，1 标量/token/head

估计式（Eq 4）：`<q_c,k_c> ≈ <c̄, q'>/α`，`q' = P^T q_c`。

> **α 是全篇的关键**。Theorem A.1 证明 `E[<k̄_c,q_c>/<k̄_c,k_c>] = <k_c,q_c>`（**无偏**），误差 `O(1/√D)`。正因无偏，代理分数与真实 logits **量纲可比**，才支撑 adaptive **Top-p**；只保序的 LSH/Hamming 代理只能做 Top-k。

Decode 端 INT4×Binary 四项重构（Eq 20，√D 在分子分母相消）：

```
<c̄', q̄> = 2Δ<C_b, q_u> + 2q_l·Σ C_b[i] − Δ·Σ q_u[i] − D·q_l      (c̄' = 2C_b − 1)
           └ binary×INT4 ┘  └ popcount ┘   └── 每 query 一次的标量 ──┘
```

Theorem A.2：`B_q = Ω(log log D)` 即够；D≥128 时 **B_q=4**（这就是「INT4」）。

## 2. 代码落点

| 论文 | 参考路径 `pyimpl/rabitq.py` | vLLM 路径 |
|---|---|---|
| `C_b = sign(P^T k_c)` | `:140` `Xbarb = (Krc_rotated > 0).to(torch.int8)` | `rabitq.py:1089-1090`；打包 `:109-126` |
| `α = <c̄, P^T k_c>` | `:147` `o_Kbar = (K * Kbar).sum(-1)` | `k_bar_dot_k`（存为 α·√D） |
| `c̄ = (2C_b−1)/√D` | `:143`, `:260` | `x_bar = 2b−1`（√D 相消，注释见 `:940`） |
| Eq 4 除以 α | `:267` | `.cu:361` |
| Eq 20 四项重构 | ❌ **无 query 量化**（`:257`） | ✅ `.cu:350-362` |
| Eq 2 还原 | `:277-280` | `.cu:364-365` |
| Alg 3 三分搜索 Top-p | ❌ 用 torch sort+cumsum（`:392-398`） | ✅ `.cu:799-884` 逐字匹配 |

**两处实现巧思（非 bug，勿"修"）**：

1. **对未归一化的 `Krc` 取符号**（`:137→:140`）与对 `k_c` 取符号**完全等价**——除以正标量不改符号。实测 bit 完全一致。
2. **query 故意不归一化**（`:257`，注释于 `:266`）。因 `<q−c_q, k_c> = ‖q−c_q‖·<q_c,k_c>`，Eq 2 第 1 项所需的 `‖q−c_q‖` 被**隐式折叠**进未归一化 query，省一次归一化。代数上**精确等于 Eq 2**（实测恒等误差 8.9e-15）。

**旋转约定**：代码 row-vector，`inv_rotation(x)=x@P.T`、`rotation(x)=x@P`；key(`:137`) 与 query(`:254`) 用**同一变换**故自洽。严格说 `P_code = P_paper^T`，但随机正交阵与其转置同分布 → 统计等价。

## 3. Index 空间开销：论文声明 vs 实测

D=128、bf16、K+V = 512 B/token/head：

| | B/token/head | vs KV |
|---|---|---|
| 论文 C.1 声明（binary 16 + α 2） | **18** | **3.5%** |
| 论文 Eq2 实际所需（+‖k−c_k‖ +⟨c_q,k⟩） | 22 | 4.3% |
| **参考路径实测**（codes **int8** 128 + norms 2 + o_Obar f32 4 + cq_dot_kr 2） | **136** | **26.6%** |
| **vLLM 实测**（x_b **uint8** 128 + packed int32 16 + sum_x_b 4 + 2 + 2 + 2） | **154** | **30.1%** |

- 论文 C.1 **漏算**了 Eq 2 自身需要的两个逐 key 标量（`‖k−c_k‖`、`⟨c_q,k⟩`）。
- 参考路径用 `int8` 存 1 bit（8× 膨胀），是精度模拟器的合理取舍——**但不能用它论证论文压缩率**。
- vLLM **同时保留 packed 与 unpacked 两份**（`rabitq.py:1102-1130`），而 unpacked `x_b_gpu` 在活跃路径**只当 `is not None` 哨兵**用，从不参与计算 → 白付 128 B/token/head。删掉它索引即降到 26 B（5.1%，接近论文 3.5%）。
- 另：`metadata_capacity = num_prefill + max(num_prefill*10, 512)`（`:1099`）→ **11× 超分配**，`torch.empty` 立即实占（L=8k/H=8/32层 ≈ 3.5 GB）。
- 索引是**纯增量**开销（`RabitQAttentionSpec` 继承 `FullAttentionSpec`，KV 未压缩）→ vLLM 总显存 ≈ 1.30× baseline。

## 4. 已证实的缺陷

### 4.1 🔴 `rabitq.py` 把旋转矩阵 P 降级为 bf16 并写回（参考路径）

`rabitq.py:42-49` 的 `_get_rotation` **把 dtype 转换结果写回 `self.rotation_matrices[layer_id]`**。触发链：`:137` 用 bf16 `Krc` → P 被转 bf16 写回；`:144` 用 f32 `Kbar_unrotated` → 已损坏的 P 转回 f32（**精度不可恢复**）。

| 文件 | `max\|P·Pᵀ − I\|` |
|---|---|
| `rabitq.py`（README 称 primary/多 GPU 版） | **1.65e-03** |
| `rabitq_old.py`（只转局部变量，不写回） | **4.77e-07** |

正交性劣化 ~3500×，直接污染 α 与 Eq 4。**两文件算法逐字符相同**，纯工程重构引入的数值回退 → 两者跑出的精度数字不可比。
**修**：照 `rabitq_old.py:34-50`，只返回局部变量。

### 4.2 🔴 vLLM Top-p 下 mask 恒为全 1 → 退化 full attention

CUDA score kernel 对 head 取 **max**，输出 **2-D** `{num_tokens, num_quantized}`（`.cu:498`、`:305-372`）；Python 侧按 3-D 处理（`rabitq.py:1786`）：

```python
topk_mask_direct = result.any(dim=0).any(dim=0)   # 2-D 输入 → 0-dim 标量
topk_mask_unpacked[:num_quantized].copy_(...)     # :1796 标量被广播填满
```

Top-p 恒至少选中最大元素 ⟹ 标量恒 True ⟹ **全选**。实证复现：12/12 全选。
`if topp is not None:`（`:1918`）使 top-p **优先于** top-k，而 top-p 正是实验默认（HEAD commit = `add-llama32-longbench-rabitq095`）。
**⟹ 该分支上任何 top-p 稀疏率/加速比结论都不成立。** Top-k 分支不受影响。

### 4.3 🟠 `scaled_scores` 算完即弃

`rabitq.py:1922-1923`：算了 `scores/√head_size` 却对**未缩放** `scores` 做 softmax。论文 Alg 2 line 12 要求 `softmax(S_orig/√D)`。**必须与 4.2 同时修**——两 bug 方向相反（一个全选、一个过紧），当前被前者掩盖；只修 4.2 会让 recall 立刻崩。
参考路径无此问题（`:384` 正确缩放）。

### 4.4 🟠 论文 §4.2 三项 kernel 技术只有一项在活跃路径

backend 调的是**非 warp** 版（`rabitq.py:1897`）。

| 论文 4.2 | 状态 |
|---|---|
| (a) Packed Binary 8× 带宽 | ⚠️ kernel 读带宽成立；但 unpacked 副本仍常驻 → 存储反增 |
| (b) **Shared Memory Tiling** | ❌ 只在**从不被调用**的 warp kernel（`.cu:149-169`）；活跃 kernel `.cu:308` 直读 global |
| (c) 128-bit 向量化加载 | ✅ 活跃 kernel `.cu:322-330` `uint4` |

**warp kernel 全仓仅被 `_custom_ops.py`/bindings/`test/test_kernel_benchmark.py` 引用，无 backend 调用**——而**论文 Table 5 的 3.01×–3.43× 正是它的微基准**。即 Table 5 测的 kernel 不在端到端路径上，其加速不流入 Fig 2/3 的 2.16×/3.88×。没有任何 kernel 同时具备 4.2(b)+(c)。

### 4.5 🟡 Top-p 语义与论文不一致（参考路径）

`:389` 的 softmax **只在量化中段归一化**——恒选的 prefix(128, `:360-362`) 与未量化 tail(`:376-378`) **不进分母**。故 `top_p=0.95` 实为「中段重归一化质量的 95%」，非论文的全局注意力质量占比；实际全局 recall 高于 p。**报告的 p 值需按此解释。**
另 `:398` 用 `cumsum <= top_p` **排除跨越 token**（标准 nucleus 应包含），系统性少选 ~1 token/head/step。

### 4.6 🟡 其它

- **P 是 per-layer 而非 per-head**（`:83`）：同层各 head 共用一个旋转 → 量化误差**相关**，削弱随机旋转独立性。
- **被 skip 的层仍建索引**：prefill hook（`attention.py:318-343`）无 `layer_id >= start_layer` 守卫，decode 侧有（`:390-392`）→ 第 0/1 层索引建了但永不使用。
- **index 建在 repeat_kv 后的 expanded heads 上**（`attention.py:326`）→ GQA 下 codes/norms/α 重复 n_rep 份（8B 模型 3/4 冗余）。
- **P 无固定 seed**：依赖全局 `seed_everything(42)` 的 RNG 流位置，且每样本 reset 重抽。
- ✅ **已排除**：QR 缺 Mezzadri sign correction **无害**——估计量对 P 行符号翻转严格不变（5.6e-17），且 raw QR 与 Haar-corrected 的偏差各 4000 次采样均在 2 SE 内。

## 5. 已验证的数学恒等式（float64，独立复刻）

| 断言 | 结果 |
|---|---|
| `sign(rot(Krc)) == sign(rot(k_c))` | **True** |
| `o_Kbar == α == <c̄, P^T k_c>` | 3.3e-16 |
| `α == ‖P^T k_c‖₁/√D` | 3.3e-16 |
| Eq 2 重构代数恒等 | 8.9e-15 |
| **Theorem A.1 无偏性**（300× 随机 P） | bias −0.0019 vs 1 SE 0.0037 → 无显著偏差 ✅ |
| **Eq 14 误差界 O(1/√D)** | std 0.064 ≤ 1/√128 = 0.088 ✅ |

## 6. 端到端实测（A100 GPU0，论文原模型）

Llama-3.1-8B-Instruct + `configs_rabitq/rabitq_0.95.json`，2906-token passkey prompt：

```
generated: '8317. ...'          ← passkey 正确召回
selector invocations: 330 (30 layers × 11 steps；第 0/1 层已 skip ✓)
mean selected ratio : 22.28%    (KV read −77.7%)
min / max ratio     : 10.19% / 41.41%   ← 逐 head 自适应 budget ✓
```

印证论文核心 claim：budget 随 head/step 自适应（波动 4×）而非固定 Top-k；22.28% 与论文 LongBench 的 17.33%(p=0.95) 同量级（差异源于 prompt 更短 → 固定 prefix+tail 占比更高）。**仅适用于参考路径**；vLLM 路径因 §4.2 无稀疏性。

## 7. 修复优先级

1. `rabitq.py:42-49` — `_get_rotation` 勿写回（否则所有参考路径精度数字建立在 1e-3 正交性的 P 上）
2. `rabitq.py:1786`/`:1483` — 按 2-D 修 reduction，加 `assert result.ndim == 2`
3. `rabitq.py:1923` — softmax 用 `scaled_scores`（**必须与 2 同时**）
4. 确认 head 维度语义：kernel 的 max-over-head 是有意的 union 近似，还是应改为 per-head Top-p（对齐论文与参考路径）？**需作者拍板**
5. 释放 `x_b_gpu`；修 11× 超分配与 request state 泄漏
6. 若要 Table 5 的收益进入端到端，需把 backend 切到 warp kernel（或声明 Table 5 仅为微基准）

## 8. 硬件/环境注意事项

- **`gpuserver` 只有 2 块 A100**：GPU **0/1** = A100-SXM4-80GB (SM 8.0)；**GPU 2/3 = Tesla V100 (SM 7.0)**，因 `flash-attn` FA2 要求 SM80+ 而**不可用于本仓库**（RaBitQ 的 CUDA kernel 本身无 arch gate，卡住的是 flash-attn 与 vLLM V1）。
- **`requirements.txt` 的 pin 自相矛盾**：`torch==2.5.0` + `flash-attn==2.6.3` 互斥——v2.6.3 只有 torch 2.0–2.4 的 wheel。已建 env 用 `flash_attn 2.7.4.post1+cu12torch2.5`（预编译，FA2 接口稳定）。**建议更新 requirements.txt**。
- conda env **`rabitqcache`**：py3.10 / torch 2.5.0+cu124 / transformers 4.45.2 / flashinfer 0.2.0.post1 / flash_attn 2.7.4.post1 / `pip install -e .`。
- `setup.py` 仅打包不构建 `csrc/`；root top-p 走 flashinfer JIT，**RaBitQ 参考路径不依赖它**（`pyimpl/rabitq.py` 纯 torch）。
- 本地模型：`/mnt/Models/meta-llama/Llama-3.1-8B-Instruct`、`/mnt/Models/longchat-7b-v1.5-32k`（**论文两个模型都有**）。HF 网络不通 → `HF_HUB_OFFLINE=1` + 本地路径。HF cache 的 TinyLlama **缺 tokenizer**。
- 论文 §5.1：效率实验跑在 **Hopper** 上，A100 数字本就不会等同论文。
</content>
