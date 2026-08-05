#!/usr/bin/env python3
"""Export small Git-friendly metrics from a frozen RUN under outputs/.

Bulk lives in outputs/budget-ratio-topp/<RUN_TAG>/.
Writes experiments/budget-ratio-topp/metrics/*.json for `dvc metrics show`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_params(path: Path) -> dict:
    # Minimal YAML subset: key: value (strings/bools/ints); ignore comments/blanks.
    out: dict = {}
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if ":" not in s:
            continue
        k, v = s.split(":", 1)
        k, v = k.strip(), v.strip().strip("'\"")
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def summarize_task_json(path: Path) -> dict:
    data = json.loads(path.read_text())
    rows = []
    for r in data.get("results", []):
        rows.append(
            {
                "top_p": r.get("top_p"),
                "kv_len": r.get("kv_len"),
                "mean_selected_tokens": round(float(r.get("mean_selected_tokens", 0)), 2),
                "mean_selected_ratio_pct": round(
                    float(r.get("mean_selected_ratio", 0)) * 100.0, 3
                ),
                "min_head_ratio_pct": round(float(r.get("min_head_ratio", 0)) * 100.0, 3),
                "max_head_ratio_pct": round(float(r.get("max_head_ratio", 0)) * 100.0, 3),
                "num_decode_steps": r.get("num_decode_steps"),
                "num_gen_tokens": r.get("num_gen_tokens"),
            }
        )
    return {
        "task": data.get("task"),
        "sample_index": data.get("sample_index"),
        "sample_id": data.get("sample_id"),
        "dataset_length": data.get("dataset_length"),
        "model": data.get("model"),
        "quantize_interval": data.get("quantize_interval"),
        "max_context_tokens": data.get("max_context_tokens"),
        "by_top_p": rows,
    }


def summarize_head_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    out_rows = []
    for r in data.get("results", []):
        hm = r.get("head_mean_over_layers") or []
        all_r = r.get("all_ratios") or []
        out_rows.append(
            {
                "top_p": r.get("top_p"),
                "mean_ratio_pct": round(float(r.get("mean_ratio", 0)) * 100.0, 3),
                "head_mean_min_pct": round(min(hm) * 100.0, 3) if hm else None,
                "head_mean_max_pct": round(max(hm) * 100.0, 3) if hm else None,
                "layer_head_min_pct": round(min(all_r) * 100.0, 3) if all_r else None,
                "layer_head_max_pct": round(max(all_r) * 100.0, 3) if all_r else None,
                "num_heads": r.get("num_heads"),
                "num_layers_used": r.get("num_layers_used"),
                "kv_len": r.get("kv_len"),
            }
        )
    return {
        "task": data.get("task"),
        "sample_index": data.get("sample_index"),
        "by_top_p": out_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", type=Path, default=Path("."))
    ap.add_argument(
        "--outputs-root",
        type=Path,
        default=Path("../../outputs/budget-ratio-topp"),
    )
    ap.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = ap.parse_args()

    params = load_params(args.exp_root / args.params)
    run_tag = params.get("primary_run_tag", "")
    run_dir = args.outputs_root / run_tag
    if not run_dir.is_dir():
        raise SystemExit(f"missing RUN bulk: {run_dir}")

    hotpot = summarize_task_json(run_dir / params.get("hotpotqa_json", "hotpotqa_llama32_1b.json"))
    nqa = summarize_task_json(
        run_dir / params.get("narrativeqa_json", "narrativeqa_llama32_1b.json")
    )
    heads = summarize_head_json(
        run_dir / params.get("head_ratio_json", "head_ratio_hotpotqa_Llama-3.2-1B-Instruct_idx103.json")
    )

    metrics_dir = args.exp_root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    hotpot_path = metrics_dir / "hotpotqa.json"
    nqa_path = metrics_dir / "narrativeqa.json"
    heads_path = metrics_dir / "head_ratio_hotpotqa.json"
    summary_path = metrics_dir / "summary.json"

    hotpot_path.write_text(json.dumps(hotpot, indent=2) + "\n")
    nqa_path.write_text(json.dumps(nqa, indent=2) + "\n")
    heads_path.write_text(json.dumps(heads, indent=2) + "\n")

    # Flat-ish summary for dvc metrics / dvc exp show
    summary = {
        "campaign_id": params.get("campaign_id"),
        "primary_run_tag": run_tag,
        "run_label": params.get("run_label", ""),
        "model": hotpot.get("model") or params.get("model_name"),
        "track": "accuracy_reference",
        "hotpotqa_mean_ratio_pct_by_top_p": {
            str(r["top_p"]): r["mean_selected_ratio_pct"] for r in hotpot.get("by_top_p", [])
        },
        "narrativeqa_mean_ratio_pct_by_top_p": {
            str(r["top_p"]): r["mean_selected_ratio_pct"] for r in nqa.get("by_top_p", [])
        },
        "hotpotqa_p0.95_mean_ratio_pct": next(
            (
                r["mean_selected_ratio_pct"]
                for r in hotpot.get("by_top_p", [])
                if abs(float(r["top_p"]) - 0.95) < 1e-9
            ),
            None,
        ),
        "narrativeqa_p0.95_mean_ratio_pct": next(
            (
                r["mean_selected_ratio_pct"]
                for r in nqa.get("by_top_p", [])
                if abs(float(r["top_p"]) - 0.95) < 1e-9
            ),
            None,
        ),
        "artifacts": {
            "figures": [
                "head_ratio_by_head_hotpotqa_Llama-3.2-1B-Instruct_idx103.png",
                "head_ratio_hist_hotpotqa_Llama-3.2-1B-Instruct_idx103.png",
            ],
            "run_dir": str(run_dir),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {summary_path}")
    print(f"  hotpotqa p0.95 mean_ratio_pct={summary['hotpotqa_p0.95_mean_ratio_pct']}")
    print(f"  narrativeqa p0.95 mean_ratio_pct={summary['narrativeqa_p0.95_mean_ratio_pct']}")


if __name__ == "__main__":
    main()
