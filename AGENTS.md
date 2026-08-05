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
- `docs/`: durable **design** documentation only (code–paper mapping, architecture, decisions). **Never** store experiment results, metrics tables, pred dumps, or run logs here (including under `docs/experiments/`).
- `experiments/`: DVC-managed research experiment products — code, `params.yaml`, `dvc.yaml`, small `metrics/*.json`, and the experiment `README.md` (protocol / how to run). Live catalog: `experiments/catalog.yaml`.
- `outputs/`: DVC **bulk** run trees only (`outputs/<exp>/<RUN_TAG>/` + `*.dvc` pointers). All raw results (json/jsonl, figures, logs) live here under DVC.
- `benchmark_out/`: local accuracy/pred scratch (gitignored). Promote stable campaigns into `experiments/` + `outputs/` via DVC; not the archive of record.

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

Layered knowledge (Kitty / lutdecoding-style **DVC for all experiment results**):

| Layer | Path | Role |
|---|---|---|
| **Design / mechanism** | `docs/**/*.md` | Stable design, code–paper mapping, invariants, known bugs. **No experiment results.** |
| **DVC product (code + metrics)** | `experiments/<name>/` | Scripts, `params.yaml`, `dvc.yaml`, `dvc.lock`, `README.md` (protocol), `metrics/*.json` (`cache: false`). |
| **DVC bulk (raw results)** | `outputs/<name>/<RUN_TAG>/` | Pred jsonl, full logs, figures, traces. Pointers: `*.dvc` only in Git. |
| **Local scratch** | `benchmark_out/`, `/tmp` | Not archive of record. Promote into DVC or discard. |

### Hard rule: results are DVC-only (not `docs/`)

**All experiment results are managed exclusively by DVC.** Do **not** write them under `docs/` or `docs/experiments/`.

Forbidden under `docs/` (including any `docs/experiments/` path):

- Metrics tables, scoreboards, selected-ratio / budget numbers as “source of truth”
- Pred dumps, jsonl, CSV of run outcomes, figure PNGs/PDFs of experiment results
- Run logs, MANIFEST of a campaign, “thin docs” that re-host result tables

Allowed under `docs/`:

- Design notes, architecture, paper–code mapping, API/ops docs
- Optional **one-line** pointers such as “see `experiments/budget-ratio-topp/` + `dvc metrics show`” when a design doc needs evidence — never paste the table

Where results **must** live:

| Result type | Location |
|---|---|
| Diffable summary numbers | `experiments/<name>/metrics/*.json` → `dvc metrics show` |
| Raw / large artifacts | `outputs/<name>/<RUN_TAG>/` → `dvc add` / `dvc pull` |
| How to run + gates + RUN_TAG identity | `experiments/<name>/README.md` + `params.yaml` |
| Product registry | `experiments/catalog.yaml` |

Rules:

- Keep `docs/` curated for **design** only.
- Architecture docs may **cite** a DVC product path / RUN_TAG; do not embed volatile result tables.
- When a scratch run is worth keeping: add/update a DVC product under `experiments/` + bulk under `outputs/`. Never “finish” by writing `docs/experiments/...md` with numbers.
- Never invent or hand-edit DVC content hashes (`md5` in `*.dvc` / `dvc.lock`).

## Experiment & DVC Policy

Reference layout: `~/Code/lutdecoding.cpp` Kitty-style **`experiments/` + `outputs/`**.  
**Difference from lutdecoding:** this repo does **not** use `docs/experiments/` for campaign narratives or results — everything experimental goes through DVC.

### Mandatory: run experiments with `dvc exp`

**All research experiments and parameter variants MUST be executed via `dvc exp run`.**  
Do **not** treat ad-hoc shell/`python` invocations or lone `dvc repro` as the official experiment record.

| Action | Required command |
|---|---|
| Run / re-run a product stage with params | `dvc exp run -n <name> -S <key>=<val> … experiments/<prod>/dvc.yaml:<stage>` |
| List experiment versions | `dvc exp list` |
| Compare multi-version results | `dvc exp show` / `dvc exp show --only-changed` |
| Diff params or metrics between revs | `dvc params diff <revA> <revB>` · `dvc metrics diff <revA> <revB>` |
| Metrics table (workspace / all commits) | `dvc metrics show` · `dvc metrics show -A` |

**Hard requirements for agents and humans:**

1. **SCM must stay on.** Keep `core.no_scm` false (`dvc config core.no_scm false`). `dvc exp` requires a Git repository.
2. **Every intentional experiment gets a named exp.** Prefer `dvc exp run -n <short-name> …` so versions show up in `dvc exp list` / `dvc exp show`.
3. **Parameter changes go through `-S`**, not silent hand-edits of `params.yaml` without an exp. Flat keys only in `params.yaml` (Hydra `-S` / `dvc exp -S` compatible).
4. **Do not skip exp for “just one more run.”** Smoke debugging may use bare `python`, but any result that will be cited, compared, or retained must be produced (or re-exported) under `dvc exp run` so multi-version history is queryable.
5. **After GPU/raw collection:** write bulk under `outputs/<name>/<RUN_TAG>/`, `dvc add` it, then **`dvc exp run`** the product’s `summarize` (or full pipeline) so metrics lock to that RUN_TAG.
6. **Query before claiming.** When discussing results, load numbers via `dvc metrics show` / `dvc exp show` / `dvc metrics diff`, not from chat memory or `docs/`.

Canonical pattern:

```bash
# From repo root (or cd into experiments/<name> and use dvc.yaml:stage)
dvc exp run -n <exp-name> \
  -S primary_run_tag=<RUN_TAG> \
  -S run_label=<label> \
  experiments/<name>/dvc.yaml:summarize

dvc exp list
dvc exp show --only-changed
dvc metrics show experiments/<name>/metrics/summary.json
```

Anti-patterns for execution:

- Running only `python measure_*.py` and declaring that the campaign result  
- Updating `params.yaml` + `dvc repro` without `dvc exp run` when comparing variants  
- Leaving `core.no_scm=true` (breaks `dvc exp`)  
- Overwriting the same RUN_TAG bulk in place when protocol changed (use a new RUN_TAG + new exp)

### Three-layer contract (Git vs DVC)

```text
Git  = code + meta (dvc.yaml, dvc.lock, *.dvc, params.yaml, metrics JSON, experiment README)
DVC  = content-addressed bulk under outputs/ + pipeline runner
```

| Concern | Tool |
|---|---|
| Source, configs, experiment scripts, README | **Git** |
| Large pred dumps, logs, figures, traces | **DVC** → `outputs/` |
| Diffable summary numbers | **DVC metrics** → `experiments/<name>/metrics/*.json` (`cache: false`) |
| Which bulk version is “current” | Git commit of `*.dvc` / `dvc.lock` + `dvc pull` |

### `experiments/<name>/` (git-tracked product)

```text
experiments/<name>/
  README.md       # how to run, gates, primary RUN_TAG, provenance (no big tables)
  params.yaml     # flat keys only (Hydra -S / dvc exp -S friendly)
  dvc.yaml        # stages; wdir is this directory
  dvc.lock
  *.py            # export_metrics, runners (small)
  metrics/*.json  # small, metrics: cache:false  ← result summaries live here
```

- Register live products in `experiments/catalog.yaml` (`name`, `role`, `path`, `outputs`, `primary_run_tag`; optional `readme` path under `experiments/` only).
- Prefer few **live** products. Historical bulk stays as old RUN_TAGs under `outputs/`, not as `docs/` pages.
- **Execution is always `dvc exp run`** (see § Mandatory: run experiments with `dvc exp` above). Example:

```bash
dvc exp run -n <exp-name> \
  -S primary_run_tag=<RUN_TAG> \
  -S run_label=<label> \
  experiments/<name>/dvc.yaml:summarize
```

### `outputs/<name>/<RUN_TAG>/` (bulk results)

```text
outputs/<name>/<RUN_TAG>/     # bulk tree (gitignored content)
outputs/<name>/<RUN_TAG>.dvc  # pointer committed to git
```

Gitignore contract (must match):

```gitignore
/outputs/**
!/outputs/**/
!/outputs/**/*.dvc
!/outputs/**/.gitignore
```

Per-product `outputs/<name>/.gitignore` should allow pointers:

```gitignore
*
!.gitignore
!*.dvc
```

- **RUN_TAG** naming: `YYYY-MM-DD-<host-or-gpu>-<topic>` (e.g. `2026-08-05-3090-topp-kv-ratio`).
- One RUN_TAG = one source/protocol identity. Protocol or code change ⇒ new RUN_TAG; do not overwrite the same tag.
- `benchmark_out/` is convenience scratch for HF LongBench pred loops only; promote into `experiments/` + `outputs/` via DVC.

### Status labels (in `experiments/<name>/README.md` or catalog notes)

| Status | Meaning |
|---|---|
| `current` | Valid baseline for the stated commit/protocol only |
| `legacy` | Older implementation/protocol; historical only |
| `superseded` | Replaced by a linked newer RUN_TAG / product |
| `incomplete` | Missing provenance/commands/artifacts; no strong claims |
| `quarantine` | Mixed/unrecoverable identity; never a baseline |

### Required provenance (every campaign)

Record in `experiments/<name>/README.md` and/or RUN `MANIFEST` under `outputs/` (DVC bulk). Minimum:

1. Goal / hypothesis and pass–fail gates  
2. Status, time window, timezone  
3. Source identity: full git commit, clean/dirty, dirty patch SHA if dirty  
4. Runtime identity: env, torch/CUDA/transformers (or vLLM) versions  
5. Hardware: GPU model, driver  
6. Model & data: paths, dtype, dataset revision / sample ids, config JSON  
7. **Actual** commands (no `...` / “same as above”)  
8. Measurement protocol: warmup, reps, seeds, metric definitions  
9. Correctness alongside performance (scores, HIT, ratio semantics)  
10. DVC paths: `metrics/` + `outputs/.../<RUN_TAG>.dvc`  
11. Limits: what the run does **not** support  

Unknowns: `unknown` / `not recorded` / `unrecoverable` — never invent historical env from the current machine.

### Agent workflow checklist

When finishing a research run:

1. Choose/update product under `experiments/` + `catalog.yaml`.  
2. Write bulk under `outputs/<name>/<RUN_TAG>/`; `dvc add` that tree.  
3. **`dvc exp run -n <exp-name> -S primary_run_tag=<RUN_TAG> … experiments/<name>/dvc.yaml:<stage>`** — mandatory; this is how metrics and multi-version history are recorded.  
4. Verify with `dvc exp list` / `dvc exp show` / `dvc metrics show`.  
5. Update `experiments/<name>/README.md` (protocol + RUN_TAG) — **do not** create `docs/experiments/...`.  
6. Commit **meta only** (code, dvc.yaml/lock, `*.dvc`, metrics) — not bulk blobs.  
7. Do not leave durable claims only in chat, `benchmark_out/`, or `docs/`.

When **citing** numbers: cite product name, RUN_TAG / exp name, commit, and `dvc metrics show` / `dvc exp show` — not a docs table.

### Relation to existing RaBitQ tracks

- **Accuracy / reference path** (`rabitqcache/`, `benchmark/`): map LongBench/RULER/GSM8K and budget-ratio runs to products under `experiments/` + bulk under `outputs/`.  
- **Efficiency / vLLM path** (`RabitQCache-Efficiency/`): separate products (e.g. `efficiency-decode`); never mix accuracy and efficiency RUN_TAGs.  
- **Design docs** (`docs/rabitqcache-*.md`): code–paper mapping and known bugs only; link `experiments/<name>/` for evidence.

### Anti-patterns (do not do)

- Writing experiment scoreboards or ratio tables into `docs/` or `docs/experiments/`  
- Committing bulk under `docs/experiments/artifacts/`  
- Treating `benchmark_out/` as permanent archive without DVC  
- Hand-editing `*.dvc` / `dvc.lock` hashes  
- Running research variants **without** `dvc exp run` (no multi-version trail)  
- Setting `core.no_scm=true` (disables `dvc exp`)  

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
