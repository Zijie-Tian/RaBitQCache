# experiments/ — research experiments (DVC-managed)

**All experiment results are managed by DVC** under `experiments/` (metrics) and
`outputs/` (bulk). Do **not** store results under `docs/` or `docs/experiments/`.

**Mandatory execution:** use **`dvc exp run`** for every research experiment /
parameter variant (not bare `python` / `dvc repro` as the only record). See root
`AGENTS.md` § **Mandatory: run experiments with `dvc exp`**.

## Live products

| Name | Role | Path |
|---|---|---|
| **`budget-ratio-topp`** | Reference-path RaBitQ **selected-KV ratio vs top_p** (+ per-head plots) | [`budget-ratio-topp/`](budget-ratio-topp/) |

Machine-readable: [`catalog.yaml`](catalog.yaml).

## Directory contract

**Git-tracked:**

```text
experiments/<name>/
  README.md  params.yaml  dvc.yaml  dvc.lock
  *.py       metrics/*.json   # small, cache:false  ← summary results
```

**Bulk (gitignore + DVC pointers):**

```text
outputs/<name>/<RUN_TAG>/ + <RUN_TAG>.dvc   ← raw results
```

## Lookup

```bash
dvc metrics show experiments/<name>/metrics/summary.json
dvc pull outputs/<name>/<RUN_TAG>.dvc
```

## dvc exp template

```bash
dvc exp run \
  -S experiments/<name>/params.yaml:<flat_key>=VAL \
  experiments/<name>/dvc.yaml:summarize
```

Keys overridden with `-S` must be **flat** in `params.yaml`.
