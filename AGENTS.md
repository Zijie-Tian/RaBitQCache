# Repository Guidelines

## Project Overview

RaBitQCache implements **Rotated Binary Quantization for KV-cache sparse retrieval** in long-context LLM inference. The repository has two distinct tracks:

- `rabitqcache/`: Python/Transformers reference path for accuracy evaluation and algorithm experiments. It monkey-patches Llama/Mistral attention and is intentionally naive in decode.
- `RabitQCache-Efficiency/vllm/`: modified vLLM tree for system-efficiency experiments with FlashInfer, paged KV cache, Triton helpers, and CUDA custom ops.

Keep these tracks separate. Changes to the reference path do not automatically affect the vLLM backend, and vice versa.

## Architecture & Data Flow

### Reference accuracy path

1. Benchmarks load a JSON sparse-attention config and call `rabitqcache.pyimpl.enable_sparse_attention()`.
2. `rabitqcache/pyimpl/attention.py` patches `LlamaAttention` / `MistralAttention` modules and attaches shared `LocalState`.
3. Prefill uses post-RoPE Q/K to train centroids and quantize keys (`rabitqcache/pyimpl/rabitq.py`).
4. Decode computes full attention logits, builds a sparse mask via selector, masks unselected tokens, then computes exact sparse attention output. This is for accuracy/reference, not speed.

Main reference flow:

```text
benchmark/*/pred.py
  -> enable_sparse_attention(model, config)
  -> patched attention_forward
  -> RabitQState.train / quantize_initial_keys
  -> rabitq_selector mask
  -> exact masked attention
```

### vLLM efficiency path

1. `CacheConfig` exposes `enable_rabitq`, `rabitq_b_q`, `rabitq_topk`, `rabitq_topp`.
2. `vllm/attention/layer.py` selects `RabitQAttentionBackend` when RabitQ and vLLM V1 are enabled.
3. Prefill accumulates Q/K statistics, runs normal FlashInfer prefill, then quantizes keys on a side CUDA stream.
4. Decode writes K/V to paged cache, updates pending-token metadata, computes approximate token scores using packed binary keys and quantized queries, then runs FlashInfer batch decode with a token mask.

Main vLLM flow:

```text
LLM(... enable_rabitq=True ...)
  -> CacheConfig / RabitQAttentionSpec
  -> RabitQAttentionImpl.forward
  -> async prefill quantization
  -> rabitq_int4_packed_binary_scores CUDA op
  -> top-k/top-p token mask
  -> RabitQBatchDecodeWrapper over paged KV cache
```

Important data model:

- Q/K are post-RoPE when RaBitQ sees them.
- Full-precision K/V cache is preserved; RaBitQ adds side metadata/indexes.
- Binary index is token-level key metadata; current vLLM decode mask is token-level and shared rather than fully per-head.

## Key Directories

- `rabitqcache/pyimpl/`: reference sparse-attention implementations and config/state logic.
  - `attention.py`: monkey-patched attention entry point.
  - `rabitq.py`: centered RabitQ state, key quantization, selector.
  - `rabitq_no_center.py`: no-centering ablation.
  - `state.py`: selector/estimator/pruner enums and budget/score trackers.
- `rabitqcache/kernel/`: root CUDA/Triton helpers exported to the reference path.
  - `cuda/sampling.py`: FlashInfer-style top-p mask wrapper.
  - `triton/*.py`: DoubleSparse/SageAttention-derived helper kernels.
- `csrc/`: root CUDA top-p mask source/header. No standalone build manifest was observed here.
- `benchmark/`: accuracy benchmark drivers, configs, scripts, and result pipelines.
  - `configs/`: JSON configs for Full, Quest, DS, SnapKV, SparQ, RaBitQ, no-center ablations.
  - `LongBench/`, `RULER/`, `GSM8K/`, `AIME25/`, `passkey/`: benchmark-specific predictors/evaluators.
  - `scripts/`: shell wrappers for benchmark runs and downloads.
- `RabitQCache-Efficiency/test/`: standalone vLLM smoke/performance/kernel scripts.
- `RabitQCache-Efficiency/vllm/`: modified vLLM tree.
  - `vllm/v1/attention/backends/rabitq.py`: main RabitQ backend.
  - `vllm/v1/attention/backends/rabitq_ops.py`: Triton helpers.
  - `vllm/v1/attention/backends/rabitq_flashinfer_ops.py`: custom FlashInfer decode variants.
  - `vllm/csrc/rabitq_int4_binary.cu`: CUDA scoring/top-p kernels.
  - `vllm/csrc/torch_bindings.cpp`: custom op registration.
- `docs/`: durable project documentation. Promote reusable summaries, design notes, and decisions here; do not leave them only in `outputs/`.

## Development Commands

### Root accuracy package

```bash
conda create -n rabitqcache python=3.10
conda activate rabitqcache
pip install -r requirements.txt
pip install -e .
```

Pinned root dependencies are in `requirements.txt`:

```text
torch==2.5.0
flashinfer-python==0.2.0.post1
transformers==4.45.2
accelerate==1.0.1
flash-attn==2.6.3
datasets==3.0.1
```

### Accuracy benchmarks

Run from `benchmark/` unless a script says otherwise:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_longbench.sh configs/configs_rabitq/rabitq_0.65.json
bash scripts/eval_longbench.sh

CUDA_VISIBLE_DEVICES=0 bash scripts/run_ruler.sh configs/configs_rabitq/rabitq_0.65.json 4096
bash scripts/eval_ruler.sh results_ruler/Meta-Llama-3.1-8B-Instruct/rabitq_0.65

CUDA_VISIBLE_DEVICES=0 bash scripts/run_gsm8k.sh configs/configs_rabitq/rabitq_0.65.json
CUDA_VISIBLE_DEVICES=0 bash scripts/run_gsm8k.sh configs/config_full.json 200
```

Caveats:

- Many scripts hard-code local model, venv, and external RULER paths under `/mnt/user-ssd/your_user/...` or placeholders. Fix paths before running.
- `benchmark/scripts/run_longbench.sh` currently runs only `passage_retrieval_en`; broader task lists are commented.
- Full RULER defaults to very long contexts (`65536`, `98304`) and is not a quick smoke test.
- `benchmark/run.py` schedules multi-GPU LongBench sweeps via `nvidia-smi`; do not run casually.

### vLLM efficiency build

README shows hyphenated requirement filenames, but this checkout contains `requirements/*.txt`. Prefer the observed files:

```bash
cd RabitQCache-Efficiency/vllm
pip install $(python -c "import tomllib; print(' '.join(tomllib.load(open('pyproject.toml', 'rb'))['build-system']['requires']))")
pip install -r requirements/build.txt -r requirements/cuda.txt -r requirements/common.txt
export CMAKE_GENERATOR="Unix Makefiles"
pip install -e . --no-build-isolation -v
```

Expected efficiency runtime:

- Python 3.10+ for this repo’s experiments.
- CUDA 12.8+ per README.
- NVIDIA GPU compute capability 8.0+ recommended.
- vLLM build requires Torch 2.8.0.

Useful vLLM build knobs:

```bash
MAX_JOBS=8 NVCC_THREADS=1 pip install -e . --no-build-isolation -v
CMAKE_BUILD_TYPE=Debug pip install -e . --no-build-isolation -v
VLLM_DISABLE_SCCACHE=1 pip install -e . --no-build-isolation -v
```

## Code Conventions & Common Patterns

- Python uses `snake_case`; enums use uppercase names and config strings are uppercased into enum values.
- Keep tensor shape comments current. They are part of the code contract, especially around `[bs, heads, q_len, kv_len]`, `[num_tokens, num_kv_heads, head_size]`, and paged KV shapes.
- Reference path relies on mutable global/singleton state:
  - `attention.local_state`
  - `rabitq._rabitq_state`
  - `rabitq_no_center._rabitq_no_center_state`
  Reset per sample when running multiple examples in one process.
- `enable_sparse_attention()` expects config sections: `compressor`, `selector`, `weight_estimator`, `weight_pruner`. Each needs a `type` key.
- vLLM path uses dataclasses for runtime/layer/request metadata. Keep layer state keyed by unique `layer_name`; falling back to `unknown_layer` would merge states across layers.
- vLLM optimized paths should fallback once and log via `logger.warning_once` / `logger.info_once` rather than crashing unless an invariant is violated.
- CUDA custom ops follow vLLM style: validate with `TORCH_CHECK`, use `OptionalCUDAGuard`, current CUDA stream, `C10_CUDA_KERNEL_LAUNCH_CHECK`, and register in `torch_bindings.cpp`.
- Root CUDA style: `csrc/.clang-format` uses Google style, column limit 100, left pointer alignment.
- vLLM CUDA/C++ style: `RabitQCache-Efficiency/vllm/.clang-format` uses Google style, 2-space indent, column limit 80, no include sorting.

Common footguns:

- There are two Top-p implementations: root FlashInfer-style `flashinfer::top_p_*_return_mask` and vLLM `torch.ops._C.top_p_mask`.
- There are two RaBitQ systems: reference `rabitqcache/pyimpl` and vLLM backend. Confirm target before editing.
- vLLM packed score kernels require `head_size % 32 == 0` and contiguous packed binary metadata.
- `RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq.py` currently computes `scaled_scores` in the Top-p branch but softmaxes `scores`; changing this changes behavior.
- vLLM query fused Triton preprocess is present but disabled by `_USE_FUSED_KERNEL = False`; active path uses a `torch.compile`d Python helper.
- Reference decode asserts `attention_mask is None`; mask support would require broader changes.
- Reference `RabitQState.distances()` concatenates quantized chunks during decode; do not copy that pattern into performance paths.

## Important Files

- `README.md`: top-level installation, benchmark, and efficiency instructions.
- `requirements.txt`: root accuracy dependency pins.
- `setup.py`: root `rabitqcache==0.1` packaging only.
- `pyrightconfig.json`: Python 3.10/Linux type-check config with many diagnostics disabled.
- `benchmark/configs/rabitq_example.json`: minimal RaBitQ config example.
- `benchmark/configs/config_full.json`: full-attention baseline config.
- `benchmark/LongBench/pred.py`: HF model load, sparse-attention enablement, manual decode loop, budget/score logging.
- `benchmark/RULER/evaluate.py`: local RULER evaluator that avoids external NeMo dependency.
- `RabitQCache-Efficiency/test/test_rabitq.py`: vLLM+LMCache RabitQ smoke script; model path is a placeholder.
- `RabitQCache-Efficiency/test/test_kernel_benchmark.py`: CUDA kernel correctness/performance benchmark.
- `RabitQCache-Efficiency/test/test_longbench_performance.py`: long-context vLLM performance harness with hard-coded sample IDs.
- `RabitQCache-Efficiency/vllm/pyproject.toml`: vLLM build/tool config, Ruff/Mypy/Pytest markers.
- `RabitQCache-Efficiency/vllm/CMakeLists.txt`: vLLM extension build; includes `csrc/rabitq_int4_binary.cu`.

## Documentation Policy

- Treat `outputs/` as a temporary scratch/export directory. It is git ignored and should not be the durable home for research results.
- When an `outputs/` artifact contains reusable findings, summarize or reorganize it into `docs/` before considering the work complete.
- Keep `docs/` curated: prefer concise design summaries, decision records, and verification notes over raw transcripts or unreviewed dumps.
- If preserving provenance matters, include a short source/provenance section inside the docs page instead of committing the raw `outputs/` sidecar.

## Runtime/Tooling Preferences

- Root accuracy code: Python 3.10, pip/conda, Torch 2.5.0, Transformers 4.45.2, FlashAttention 2, FlashInfer Python 0.2.0.post1.
- Efficiency code: vendored vLLM, setuptools/CMake, Torch 2.8.0, CUDA 12.8+, FlashInfer, LMCache. Build with `pip install -e . --no-build-isolation -v` from `RabitQCache-Efficiency/vllm`.
- No JS build path was observed. `RabitQCache-Efficiency/.nvmrc` says Node 22, but the active project is Python/CUDA/vLLM.
- Root Pyright config is permissive; do not assume type checker catches shape/runtime errors.
- vLLM subtree has Ruff, Mypy, Pytest markers, Typos, Isort, and pre-commit config. Apply vLLM conventions only inside the vendored vLLM subtree.
- Prefer targeted validation. Full benchmark scripts are GPU/model/data heavy.

## Testing & QA

There is no conventional pytest/unittest suite in the inspected project-specific areas. QA is mostly standalone scripts and benchmark pipelines.

Lightweight checks for Python-only changes:

```bash
python -m compileall rabitqcache
python -m py_compile RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq.py \
  RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq_ops.py \
  RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq_flashinfer_ops.py
```

Targeted heavier checks when explicitly needed and paths/models are configured:

```bash
cd RabitQCache-Efficiency
python test/test_rabitq.py
python test/test_kernel_benchmark.py
python test/test_longbench_performance.py --samples 10k,20k,30k
```

Evaluation-only scripts are lighter if prediction files already exist, but they still write summaries/results:

```bash
python benchmark/GSM8K/eval.py --pred_dir <pred_dir>
python benchmark/AIME25/eval.py --pred_dir <pred_dir>
python benchmark/RULER/evaluate.py --data_dir <pred_dir>
python benchmark/LongBench/eval.py --model Meta-Llama-3.1-8B-Instruct --output-dir <output_dir>
```

Avoid casual runs unless requested:

- `benchmark/run.py` multi-GPU scheduler.
- `benchmark/scripts/run_longbench_70b.sh` and `benchmark/test_70b_basic.py`.
- Full `benchmark/scripts/run_ruler.sh` default long-context run.
- Full AIME/GSM8K/LongBench generation jobs.
- CUDA kernel benchmark unless validating custom ops.

When changing CUDA/vLLM ops, update and validate all layers together:

```text
CUDA implementation -> torch_bindings.cpp -> vllm/_custom_ops.py -> backend callsites
```
