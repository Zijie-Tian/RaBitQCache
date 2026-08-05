# budget-ratio-topp

Research experiment (Kitty layout + DVC). **Accuracy / reference path** only
(`rabitqcache/pyimpl`), not vLLM efficiency.

## Research question

How does RaBitQ **selected KV-cache ratio** scale with Top-p (`top_p`), and how
are ratios distributed across heads?

- Mean selected tokens / true `kv_len` over decode steps (layers > 1, head-averaged).
- Per-head and per-(layer, head) distributions for the same sample.

### Gates (informal)

| Gate | Pass signal |
|---|---|
| G1 Monotone-ish in p | Higher `top_p` → higher mean selected ratio |
| G2 Adaptive budget | min_head ≪ max_head (not a fixed Top-k) |
| G3 Magnitude | p=0.95 mean ratio roughly O(10–20%) at ~8k context (paper LongBench ~17% on 8B is same order) |

## Layout

```text
experiments/budget-ratio-topp/          # Git: code + DVC meta + small metrics
├── README.md  params.yaml  dvc.yaml  dvc.lock
├── measure_topp_kv_ratio.py
├── plot_head_ratio_vs_topp.py
├── export_metrics.py
└── metrics/*.json

outputs/budget-ratio-topp/              # bulk (DVC)
└── 2026-08-05-3090-topp-kv-ratio/ + .dvc
```

## Primary RUN

| Item | Value |
|---|---|
| RUN_TAG | `2026-08-05-3090-topp-kv-ratio` |
| Model | Llama-3.2-1B-Instruct |
| Tasks | hotpotqa (idx auto mid-length), narrativeqa; head plots on hotpotqa |
| top_p | 0.65, 0.70, 0.75, 0.80, 0.85, 0.95 |
| quantize_interval | 128 |
| max_context_tokens | 8192 |
| Hardware | RTX 3090 (CUDA_VISIBLE_DEVICES=0) |
| Track | reference `pyimpl` + SDPA prefill shim |

## Commands

**Mandatory:** use **`dvc exp run`** for any retained / comparable run (see root `AGENTS.md`).

### Re-export metrics from frozen bulk (via dvc exp)

```bash
cd experiments/budget-ratio-topp
dvc exp run -n exp-baseline \
  -S primary_run_tag=2026-08-05-3090-topp-kv-ratio \
  -S run_label=baseline \
  dvc.yaml:summarize

dvc exp list
dvc exp show --only-changed
dvc metrics show metrics/summary.json
```

Debug-only (not an official record): `dvc repro summarize` or direct `python3 export_metrics.py …`.

### Re-run measurement (new RUN_TAG — do not overwrite primary)

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN_TAG=2026-MM-DD-<host>-topp-kv-ratio
OUT=../../outputs/budget-ratio-topp/$RUN_TAG
mkdir -p "$OUT"

python3 measure_topp_kv_ratio.py \
  --model-path /home/zijie/models/Llama-3.2-1B-Instruct \
  --task hotpotqa --topps 0.65,0.70,0.75,0.80,0.85,0.95 \
  --max-gen 16 --max-context-tokens 8192 \
  --out "$OUT/hotpotqa_llama32_1b.json" | tee "$OUT/hotpotqa_llama32_1b.log"

python3 measure_topp_kv_ratio.py \
  --task narrativeqa --target-length-min 8000 --target-length-max 12000 \
  --topps 0.65,0.70,0.75,0.80,0.85,0.95 \
  --out "$OUT/narrativeqa_llama32_1b.json" | tee "$OUT/narrativeqa_llama32_1b.log"

python3 plot_head_ratio_vs_topp.py \
  --task hotpotqa --out-dir "$OUT"

# Then: dvc add ../../outputs/budget-ratio-topp/$RUN_TAG
# Update params primary_run_tag, dvc.yaml deps, dvc repro summarize
```

### Pull bulk

```bash
dvc pull outputs/budget-ratio-topp/2026-08-05-3090-topp-kv-ratio.dvc
```
