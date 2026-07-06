---
name: rabitqcache-experiment-runner
description: "Use this skill whenever the user asks to reproduce, smoke-test, debug, or verify RaBitQCache experiments in this repository, especially LongBench/RULER/GSM8K/AIME/passkey or vLLM efficiency runs. It enforces using the project’s internal scripts to start experiments, not ad-hoc custom runners, and includes row-count resume checks, output layout, and verification reporting."
---

# RaBitQCache Experiment Runner

Use this skill to run or verify experiments in the RaBitQCache repository without inventing a second launch path. The important invariant is simple: start experiments through the project’s own scripts, then add only environment variables and targeted validation around them. This keeps smoke tests representative of the real reproduction path.

## Scope

This skill covers repository-local experiment execution and smoke validation for:

- Reference accuracy track under `benchmark/` and `rabitqcache/`.
- LongBench smoke/reproduction via `benchmark/scripts/run_longbench.sh` and `benchmark/scripts/eval_longbench.sh`.
- Other benchmark entry scripts: `run_ruler.sh`, `run_gsm8k.sh`, `run_aime25.sh`, `run_passkey.sh`.
- vLLM efficiency smoke/performance scripts under `RabitQCache-Efficiency/test/`.

If the user asks for an experiment, reproduction, smoke test, 1-sample/2-sample validation, resume behavior, or GPU-parallel LongBench testing, follow this skill.

## Non-negotiable launch rule

Start experiments with project-internal scripts. Do not write a standalone Python/Bash runner to replace them.

Good:

```bash
cd benchmark
CUDA_VISIBLE_DEVICES=0 TASKS=narrativeqa MAX_SAMPLES=1 RESUME=0 \
  conda run -n rabitqcache bash scripts/run_longbench.sh configs/configs_rabitq/rabitq_0.65.json
```

Also good for multi-GPU smoke: launch several independent invocations of the same project script, each with a different `CUDA_VISIBLE_DEVICES` and `TASKS` subset.

Avoid:

- Creating `run_parallel.py`, `run_smoke.py`, or an equivalent custom scheduler.
- Calling `LongBench/pred.py` directly for normal experiment starts when a project script exists.
- Treating a generated smoke runner as evidence that the repository reproduction path works.

Direct Python entrypoints are acceptable only for syntax checks, inspecting code behavior, or when no project script exists for that benchmark.

## First steps

1. Confirm the target experiment track:
   - Accuracy/reference: `benchmark/scripts/*.sh`.
   - vLLM efficiency: `RabitQCache-Efficiency/test/*.py` and vendored `vllm/` build.
2. Read the relevant script before running it. For LongBench, inspect:
   - `benchmark/scripts/run_longbench.sh`
   - `benchmark/scripts/eval_longbench.sh`
   - `benchmark/LongBench/pred.py` only if arguments or output names matter.
   - `benchmark/LongBench/eval.py` only if score keys or result files matter.
3. Use local paths from repository context when available:
   - Model: `/mnt/data/tzj/models/Llama-3.1-8B-Instruct`
   - LongBench data: `/mnt/data/tzj/data/LongBench/data`
4. Avoid full benchmark jobs unless the user explicitly asks. Prefer smoke tests with `MAX_SAMPLES=1` or `MAX_SAMPLES=2`.

## LongBench smoke workflow

Run from `benchmark/`.

Base command shape:

```bash
CUDA_VISIBLE_DEVICES=<gpu> \
TOKENIZERS_PARALLELISM=false \
TASKS=<comma-separated-task-list> \
MAX_SAMPLES=<N> \
RESUME=<0-or-1> \
METHOD=<method-name> \
DATASET_PATH=/mnt/data/tzj/data/LongBench/data \
CONFIG_PATH=<LongBench-config-dir> \
conda run -n rabitqcache bash scripts/run_longbench.sh <algo-config-json>
```

For RaBitQ 0.65 smoke:

```bash
cd benchmark
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false \
TASKS=passage_retrieval_en MAX_SAMPLES=1 RESUME=0 METHOD=rabitq_0.65 \
DATASET_PATH=/mnt/data/tzj/data/LongBench/data \
CONFIG_PATH=LongBench/config \
conda run -n rabitqcache bash scripts/run_longbench.sh configs/configs_rabitq/rabitq_0.65.json
```

### 4-GPU LongBench task split

Use the project script once per GPU. This keeps startup aligned with repository behavior while still parallelizing work.

Suggested split for all 21 normal LongBench tasks:

```text
GPU0: narrativeqa,hotpotqa,gov_report,trec,passage_retrieval_en,repobench-p
GPU1: qasper,2wikimqa,qmsum,triviaqa,passage_count
GPU2: multifieldqa_en,musique,multi_news,samsum,passage_retrieval_zh
GPU3: multifieldqa_zh,dureader,vcsum,lsht,lcc
```

Launch these as separate project-script invocations. Do not replace them with a custom parallel runner.

### 1-sample then 2-sample validation

Use this when the user wants to prove smoke tests are not silently skipped.

1. Run 1 sample with `RESUME=0`.
   - This should rerun even if old output exists.
2. Run 2 samples with `RESUME=1`.
   - If the existing output has 1 row and expected output is 2 rows, the script should rerun that task.
3. Verify every prediction `.jsonl` has exactly 2 rows.
4. Run evaluation with the project script.

Evaluation:

```bash
cd benchmark
METHOD=rabitq_0.65 conda run -n rabitqcache bash scripts/eval_longbench.sh
```

Expected output location:

```text
benchmark_out/LongBench/<MODEL>/<METHOD>/pred/*.jsonl
benchmark_out/LongBench/<MODEL>/<METHOD>/pred/result.json
```

For `repobench-p`, the prediction file is `repobench.jsonl` because LongBench output uses the prefix before `-`.

## Resume and completeness rules

For smoke validation, line counts are the contract.

- `RESUME=0`: run the task regardless of existing output.
- `RESUME=1`: skip only when actual rows equal expected rows.
- If `MAX_SAMPLES=2` and an output file has 1 row, rerun.
- After each run, verify row counts before claiming success.

Use an eval cell or a tiny Python check rather than manual inspection when counting many files.

Example check:

```python
from pathlib import Path
import json
pred_dir = Path('benchmark_out/LongBench/Meta-Llama-3.1-8B-Instruct/rabitq_0.65/pred')
row_counts = {p.name: sum(1 for _ in p.open(encoding='utf-8')) for p in pred_dir.glob('*.jsonl')}
assert len(row_counts) == 21
assert all(v == 2 for v in row_counts.values())
result = json.loads((pred_dir / 'result.json').read_text(encoding='utf-8'))
assert not any(k.endswith('.jsonl') for k in result)
```

## Lightweight verification commands

Run only targeted checks relevant to the changed or exercised path.

For LongBench script/code changes:

```bash
conda run -n rabitqcache python -m py_compile benchmark/LongBench/pred.py benchmark/LongBench/eval.py
bash -n benchmark/scripts/run_longbench.sh
bash -n benchmark/scripts/eval_longbench.sh
```

For final GPU cleanup observation:

```bash
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
```

Do not present GPU idleness as proof of correctness; it only proves the run is no longer occupying devices.

## Other benchmark scripts

Prefer the project wrapper scripts:

```bash
cd benchmark
bash scripts/run_ruler.sh configs/configs_rabitq/rabitq_0.65.json 4096
bash scripts/eval_ruler.sh <pred_dir_or_config_dir>

bash scripts/run_gsm8k.sh configs/configs_rabitq/rabitq_0.65.json <max_samples>
bash scripts/run_aime25.sh configs/configs_rabitq/rabitq_0.65.json <task> <max_gen> <prompt_mode>
bash scripts/run_passkey.sh
```

Before running, read the script for hard-coded model paths, data paths, sequence lengths, and heavy defaults. Fix by environment variables or documented script parameters when the script supports them; otherwise report the blocker instead of bypassing the script with a custom runner.

## vLLM efficiency path

Keep this separate from the reference accuracy path. Use repository efficiency scripts:

```bash
cd RabitQCache-Efficiency
python test/test_rabitq.py
python test/test_kernel_benchmark.py
python test/test_longbench_performance.py --samples 10k,20k,30k
```

These are heavier and may require a built editable vLLM tree, CUDA compatibility, FlashInfer, and LMCache. Do not run them casually. If validating custom CUDA/vLLM op changes, inspect and validate the full chain:

```text
CUDA implementation -> torch_bindings.cpp -> vllm/_custom_ops.py -> backend callsites
```

## Reporting format

Report in Chinese unless the user asks otherwise. Keep it evidence-first:

```markdown
已完成。

## 使用的启动路径
- `<project script command pattern>`

## 输出位置
- `<path>`

## 验证结果
| 检查 | 结果 |
|---|---|
| 1 sample 项目脚本运行 | 通过 |
| 2 sample resume 重测 | 通过 |
| `.jsonl` 行数 | 21 个文件均为 2 行 |
| eval 脚本 | 通过 |

## 注意
- 未使用自定义 runner。
- GPU 空闲只说明任务已结束，不等价于准确率正确。
```

Name any skipped heavy benchmark explicitly and explain why it was not run.
