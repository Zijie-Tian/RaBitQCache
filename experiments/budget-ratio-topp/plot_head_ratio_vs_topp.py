#!/usr/bin/env python3
"""Measure & plot per-head selected-KV ratio under different RaBitQ top_p.

Produces a multi-panel figure: one subplot per top_p, x-axis = head index,
y-axis = selected ratio (mean over decode steps; layers > 1 shown as light
traces + mean bar).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

# Reuse helpers from sibling measure_topp_kv_ratio.py (same experiment dir)
import importlib.util as _ilu

_spec = _ilu.spec_from_file_location(
    "measure_topp_kv_ratio",
    Path(__file__).resolve().parent / "measure_topp_kv_ratio.py",
)
_m = _ilu.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_m)
_mock_optional_deps = _m._mock_optional_deps
build_prompt = _m.build_prompt
load_longbench_task = _m.load_longbench_task
make_algo_config = _m.make_algo_config


def collect_head_ratios(budget_info, kv_len: int, num_heads: int) -> dict:
    """Aggregate selected ratios per (layer, head), averaged over decode steps.

    Returns:
        layer_head_mean: dict[layer_id] -> np.ndarray [num_heads]
        all_ratios: flat list of all (layer, head) mean ratios
        head_mean_over_layers: np.ndarray [num_heads]
    """
    # sums[layer][head] accumulate selected counts; counts[layer] for #steps
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = defaultdict(int)

    for query_budget in budget_info._budget_num:
        for layer_id, head_budgets in query_budget.items():
            if layer_id <= 1:
                continue
            hb = head_budgets.float().cpu().numpy().reshape(-1)
            # After GQA expand, length should be num_heads
            if hb.size != num_heads:
                # fallback: if shape unexpected, take what we have
                n = min(hb.size, num_heads)
                hb = hb[:n]
                if layer_id not in sums:
                    sums[layer_id] = np.zeros(num_heads, dtype=np.float64)
                sums[layer_id][:n] += hb
            else:
                if layer_id not in sums:
                    sums[layer_id] = np.zeros(num_heads, dtype=np.float64)
                sums[layer_id] += hb
            counts[layer_id] += 1

    layer_head_mean = {}
    all_ratios = []
    head_accum = np.zeros(num_heads, dtype=np.float64)
    head_n = np.zeros(num_heads, dtype=np.float64)

    for layer_id, s in sums.items():
        mean_tokens = s / max(counts[layer_id], 1)
        ratios = mean_tokens / kv_len
        layer_head_mean[int(layer_id)] = ratios
        all_ratios.extend(ratios.tolist())
        head_accum += ratios
        head_n += 1.0

    head_mean = head_accum / np.maximum(head_n, 1.0)
    return {
        "layer_head_mean": {str(k): v.tolist() for k, v in layer_head_mean.items()},
        "all_ratios": all_ratios,
        "head_mean_over_layers": head_mean.tolist(),
        "kv_len": kv_len,
        "num_heads": num_heads,
        "num_layers_used": len(layer_head_mean),
        "num_decode_steps": int(np.mean(list(counts.values()))) if counts else 0,
    }


@torch.inference_mode()
def run_one_with_heads(
    model,
    tokenizer,
    context: str,
    question: str,
    top_p: float,
    quantize_interval: int,
    max_gen: int,
    max_context_tokens: int,
    num_heads: int,
) -> dict:
    from rabitqcache.pyimpl import enable_sparse_attention
    from rabitqcache.pyimpl.attention import (
        attention_forward as _attn_fwd,
        local_state,
        reset_sparse_config,
    )
    from rabitqcache.pyimpl.rabitq import reset_rabitq_state
    from transformers.models.llama.modeling_llama import LlamaAttention
    import types as _types

    reset_rabitq_state()
    reset_sparse_config()
    local_state.arg_set = False

    cfg = make_algo_config(top_p, quantize_interval)
    budget_info, score_info = enable_sparse_attention(
        model, cfg, enable_budget_info=True, enable_score_info=True
    )

    def _make_forward():
        def _forward(self, *args, **kwargs):
            out = _attn_fwd(self, *args, **kwargs)
            if isinstance(out, tuple) and len(out) == 3:
                return out[0], out[1]
            return out

        return _forward

    for _name, module in model.named_modules():
        if isinstance(module, LlamaAttention):
            if not hasattr(module, "num_heads"):
                module.num_heads = module.config.num_attention_heads
            if not hasattr(module, "num_key_value_heads"):
                module.num_key_value_heads = module.config.num_key_value_heads
            if not hasattr(module, "hidden_size"):
                module.hidden_size = module.config.hidden_size
            module.forward = _types.MethodType(_make_forward(), module)

    input_device = model.device
    ctx_ids = tokenizer(context, truncation=False, return_tensors="pt").input_ids[0]
    if len(ctx_ids) > max_context_tokens:
        half = max_context_tokens // 2
        context = tokenizer.decode(ctx_ids[:half], skip_special_tokens=True) + tokenizer.decode(
            ctx_ids[-half:], skip_special_tokens=True
        )

    inp = tokenizer(context, truncation=False, return_tensors="pt").to(input_device)
    if question:
        q_inp = tokenizer(question, truncation=False, return_tensors="pt").to(input_device)
        q_ids = q_inp.input_ids[:, 1:]
    else:
        q_ids = torch.empty((1, 0), dtype=torch.long, device=input_device)

    out = model(input_ids=inp.input_ids, past_key_values=None, use_cache=True)
    past = out.past_key_values
    for tid in q_ids[0]:
        out = model(
            input_ids=tid.unsqueeze(0).unsqueeze(0),
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values

    logits = out.logits[:, -1, :]
    pred = logits.argmax(dim=-1).unsqueeze(1)
    gen = [pred.item()]
    for _ in range(max_gen - 1):
        out = model(input_ids=pred, past_key_values=past, use_cache=True)
        past = out.past_key_values
        pred = out.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)
        gen.append(pred.item())
        if pred.item() == tokenizer.eos_token_id:
            break

    try:
        kv_len = past.get_seq_length()
    except Exception:
        kv_len = past[0][0].shape[2]

    head_stats = collect_head_ratios(budget_info, kv_len, num_heads)
    head_stats["top_p"] = top_p
    head_stats["mean_ratio"] = float(np.mean(head_stats["all_ratios"])) if head_stats["all_ratios"] else 0.0
    head_stats["num_gen_tokens"] = len(gen)
    head_stats["pred_text"] = tokenizer.decode(gen, skip_special_tokens=True)[:120]

    budget_info.reset()
    score_info.reset()
    reset_rabitq_state()
    return head_stats


def plot_head_ratios(results: list[dict], out_path: Path, title: str) -> None:
    n = len(results)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows), sharey=True)
    axes = np.atleast_1d(axes).ravel()

    cmap = plt.get_cmap("viridis")
    for i, st in enumerate(results):
        ax = axes[i]
        top_p = st["top_p"]
        num_heads = st["num_heads"]
        xs = np.arange(num_heads)
        head_mean = np.array(st["head_mean_over_layers"]) * 100.0

        # Per-layer light traces
        layer_map = st["layer_head_mean"]
        for j, (layer_id, ratios) in enumerate(sorted(layer_map.items(), key=lambda x: int(x[0]))):
            r = np.array(ratios) * 100.0
            ax.plot(
                xs,
                r,
                color=cmap(j / max(len(layer_map) - 1, 1)),
                alpha=0.25,
                linewidth=0.8,
                zorder=1,
            )

        # Mean over layers as thicker line + markers
        ax.plot(xs, head_mean, color="#1f4e79", linewidth=2.0, marker="o", markersize=3.5, zorder=3)
        ax.fill_between(xs, 0, head_mean, color="#4c78a8", alpha=0.15, zorder=2)

        overall = st["mean_ratio"] * 100.0
        ax.axhline(overall, color="#e45756", linestyle="--", linewidth=1.2, label=f"mean {overall:.1f}%")
        ax.set_title(f"top_p = {top_p:.2f}  (mean {overall:.1f}%)", fontsize=11)
        ax.set_xlabel("Head index")
        if i % ncols == 0:
            ax.set_ylabel("Selected KV ratio (%)")
        ax.set_xlim(-0.5, num_heads - 0.5)
        ax.set_xticks(np.linspace(0, num_heads - 1, num=min(8, num_heads), dtype=int))
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

        # Annotate min/max head
        imin, imax = int(np.argmin(head_mean)), int(np.argmax(head_mean))
        ax.annotate(
            f"h{imax}:{head_mean[imax]:.1f}%",
            xy=(imax, head_mean[imax]),
            xytext=(5, 8),
            textcoords="offset points",
            fontsize=7,
            color="#1f4e79",
        )

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle(title, fontsize=13, y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path} and {out_path.with_suffix('.pdf')}")


def plot_head_ratio_hist(results: list[dict], out_path: Path, title: str) -> None:
    """Distribution of all (layer, head) ratios — companion figure."""
    n = len(results)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), sharey=True)
    axes = np.atleast_1d(axes).ravel()

    # shared bins in percent
    all_vals = np.concatenate([np.array(st["all_ratios"]) * 100 for st in results])
    bins = np.linspace(0, max(all_vals.max() * 1.05, 5), 30)

    for i, st in enumerate(results):
        ax = axes[i]
        vals = np.array(st["all_ratios"]) * 100
        ax.hist(vals, bins=bins, color="#4c78a8", edgecolor="white", alpha=0.9)
        ax.axvline(vals.mean(), color="#e45756", linestyle="--", linewidth=1.3, label=f"mean {vals.mean():.1f}%")
        ax.set_title(f"top_p = {st['top_p']:.2f}", fontsize=11)
        ax.set_xlabel("Selected KV ratio (%)")
        if i % ncols == 0:
            ax.set_ylabel("# (layer, head)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle(title + " — (layer, head) distribution", fontsize=13, y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/home/zijie/models/Llama-3.2-1B-Instruct")
    parser.add_argument("--model-name", default="Llama-3.2-1B-Instruct")
    parser.add_argument("--task", default="hotpotqa")
    parser.add_argument("--sample-index", type=int, default=-1)
    parser.add_argument("--target-length-min", type=int, default=4000)
    parser.add_argument("--target-length-max", type=int, default=8000)
    parser.add_argument("--topps", type=str, default="0.65,0.70,0.75,0.80,0.85,0.95")
    parser.add_argument("--quantize-interval", type=int, default=128)
    parser.add_argument("--max-gen", type=int, default=16)
    parser.add_argument("--max-context-tokens", type=int, default=8192)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--out-dir",
        default=str(REPO / "benchmark_out" / "kv_ratio_topp"),
    )
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    torch.cuda.set_device(args.gpu)
    _mock_optional_deps()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompt_format = json.load(open(REPO / "benchmark/LongBench/config/dataset2prompt.json"))[args.task]
    ds = load_longbench_task(args.task)
    if args.sample_index >= 0:
        idx = args.sample_index
    else:
        cands = [
            i
            for i in range(len(ds))
            if args.target_length_min <= ds[i]["length"] <= args.target_length_max
        ] or list(range(len(ds)))
        idx = cands[len(cands) // 2]
    sample = ds[idx]
    print(f"Sample task={args.task} idx={idx} length={sample['length']}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        device_map={"": f"cuda:{args.gpu}"},
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.eval()
    num_heads = model.config.num_attention_heads

    context, question = build_prompt(
        tokenizer, sample, args.task, prompt_format, args.model_name
    )

    topps = [float(x) for x in args.topps.split(",") if x.strip()]
    results = []
    for p in topps:
        print(f"\n=== top_p={p} ===", flush=True)
        torch.cuda.empty_cache()
        st = run_one_with_heads(
            model,
            tokenizer,
            context,
            question,
            top_p=p,
            quantize_interval=args.quantize_interval,
            max_gen=args.max_gen,
            max_context_tokens=args.max_context_tokens,
            num_heads=num_heads,
        )
        results.append(st)
        hm = np.array(st["head_mean_over_layers"]) * 100
        print(
            f"kv_len={st['kv_len']} mean={st['mean_ratio']*100:.2f}% "
            f"head_mean_range=[{hm.min():.2f}%, {hm.max():.2f}%] pred={st['pred_text']!r}",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.task}_{args.model_name.replace('/', '_')}_idx{idx}"
    data_path = out_dir / f"head_ratio_{tag}.json"
    with open(data_path, "w") as f:
        json.dump(
            {
                "model": args.model_name,
                "task": args.task,
                "sample_index": idx,
                "sample_id": sample.get("_id"),
                "dataset_length": sample["length"],
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"Wrote {data_path}")

    title = f"{args.model_name} · {args.task} · sample {idx} · kv_len={results[0]['kv_len']}"
    plot_head_ratios(results, out_dir / f"head_ratio_by_head_{tag}.png", title)
    plot_head_ratio_hist(results, out_dir / f"head_ratio_hist_{tag}.png", title)


if __name__ == "__main__":
    main()
