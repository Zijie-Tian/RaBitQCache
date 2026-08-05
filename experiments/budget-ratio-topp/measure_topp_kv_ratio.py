#!/usr/bin/env python3
"""Measure RaBitQ selected-KV ratio vs top_p on one LongBench sample.

Reference-path only (rabitqcache/pyimpl). Reports mean selected tokens / kv_len
over decode steps (layers > 1, head-averaged), matching HistoryBudgetInfo semantics.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def _mock_optional_deps() -> None:
    """Allow importing rabitqcache without a working flashinfer / flash-attn."""
    # Always force a stub: a broken partial flashinfer install still fails import.
    def _missing(*_a, **_k):
        raise RuntimeError("flashinfer is mocked; rabitq path should not call it")

    fi = types.ModuleType("flashinfer")
    fi_jit = types.ModuleType("flashinfer.jit")
    fi_utils = types.ModuleType("flashinfer.utils")
    fi_jit.has_prebuilt_ops = False  # type: ignore[attr-defined]
    fi_jit.load_cuda_ops = _missing  # type: ignore[attr-defined]
    fi_jit.FLASHINFER_INCLUDE_DIR = Path("/tmp")  # type: ignore[attr-defined]
    fi_jit.FLASHINFER_CSRC_DIR = Path("/tmp")  # type: ignore[attr-defined]
    fi_jit.gen_jit_spec = _missing  # type: ignore[attr-defined]
    fi_jit.JitSpec = object  # type: ignore[attr-defined]
    fi_jit.current_compilation_context = None  # type: ignore[attr-defined]
    fi_utils.register_custom_op = lambda *a, **k: (lambda fn: fn)  # type: ignore[attr-defined]
    fi_utils.get_cuda_stream = lambda device: torch.cuda.current_stream(device).cuda_stream  # type: ignore[attr-defined]
    fi.jit = fi_jit  # type: ignore[attr-defined]
    fi.utils = fi_utils  # type: ignore[attr-defined]
    sys.modules["flashinfer"] = fi
    sys.modules["flashinfer.jit"] = fi_jit
    sys.modules["flashinfer.utils"] = fi_utils

    for name in ("tvm_ffi", "flashinfer.cpp_ext", "flashinfer.jit.core"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    try:
        import flash_attn  # noqa: F401
    except Exception:
        import transformers.modeling_flash_attention_utils as fau

        def _sdpa_flash_attention_forward(
            query_states,
            key_states,
            value_states,
            attention_mask,
            query_length,
            *args,
            is_causal=True,
            **kwargs,
        ):
            # HF flash layout: [bs, seq, heads, dim] ; GQA may have fewer KV heads
            q = query_states.transpose(1, 2)
            k = key_states.transpose(1, 2)
            v = value_states.transpose(1, 2)
            if q.size(1) != k.size(1):
                n_rep = q.size(1) // k.size(1)
                k = k.repeat_interleave(n_rep, dim=1)
                v = v.repeat_interleave(n_rep, dim=1)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, is_causal=bool(is_causal)
            )
            return out.transpose(1, 2).contiguous()

        fau._flash_attention_forward = _sdpa_flash_attention_forward

    # transformers cache API rename: attention.py still calls get_usable_length
    try:
        from transformers.cache_utils import DynamicCache, Cache

        def _get_usable_length(self, new_seq_length=None, layer_idx=None):
            if hasattr(self, "get_seq_length"):
                try:
                    return self.get_seq_length(layer_idx)
                except TypeError:
                    return self.get_seq_length()
            return 0

        for cls in (DynamicCache, Cache):
            if not hasattr(cls, "get_usable_length"):
                cls.get_usable_length = _get_usable_length  # type: ignore[attr-defined]
    except Exception:
        pass

def load_longbench_task(task: str) -> Dataset:
    pattern = (
        f"/home/zijie/.cache/huggingface/datasets/long_bench/{task}/**/*.arrow"
    )
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        raise FileNotFoundError(f"No local arrow for task={task}: {pattern}")
    return Dataset.from_file(files[0])


def build_prompt(tokenizer, sample: dict, task: str, prompt_format: str, model_name: str) -> tuple[str, str]:
    prompt = prompt_format.format(**sample)
    if task not in ("trec", "triviaqa", "samsum", "lsht"):
        if "Llama-3.2" in model_name or "Llama-3.1" in model_name:
            prompt = (
                f"<|begin_of_text|><|start_header_id|>user<|end_header_id|> {prompt} "
                f"<|eot_id|>\n<|start_header_id|>assistant<|end_header_id|>"
            )
    # Split context / question tail like LongBench/pred.py
    if task in ("qasper", "hotpotqa"):
        q_pos = prompt.rfind("Question:")
    elif task in ("multifieldqa_en", "gov_report"):
        q_pos = prompt.rfind("Now,")
    elif task == "triviaqa":
        q_pos = prompt.rfind("Answer the question")
    elif task == "narrativeqa":
        q_pos = prompt.rfind("Do not provide")
    else:
        q_pos = -1
    q_pos = max(len(prompt) - 100, q_pos)
    if q_pos is not None and q_pos > 0:
        question = prompt[q_pos:]
        context = prompt[:q_pos]
    else:
        context, question = prompt, ""
    return context, question


def make_algo_config(top_p: float, quantize_interval: int) -> dict:
    return {
        "description": f"RaBitQ top_p={top_p}",
        "compressor": {"type": "none"},
        "selector": {
            "type": "rabitq",
            "quantize_interval": quantize_interval,
            "top_p": top_p,
        },
        "weight_estimator": {"type": "none"},
        "weight_pruner": {"type": "none"},
        "use_estimated_weights_in_attn": False,
        "skip_first_two_layers": True,
    }


def summarize_budget(budget_info, kv_len: int) -> dict:
    """Aggregate selected-token stats into ratios vs true kv_len."""
    per_query = []  # mean selected tokens across layers>1, heads
    all_head_counts = []
    for query_budget in budget_info._budget_num:
        layer_means = []
        for layer_id, head_budgets in query_budget.items():
            if layer_id <= 1:
                continue
            hb = head_budgets.float().cpu()
            layer_means.append(hb.mean().item())
            all_head_counts.extend(hb.tolist())
        if layer_means:
            per_query.append(sum(layer_means) / len(layer_means))

    if not per_query:
        return {
            "num_decode_steps": 0,
            "mean_selected_tokens": 0.0,
            "mean_selected_ratio": 0.0,
            "min_head_ratio": 0.0,
            "max_head_ratio": 0.0,
            "kv_len": kv_len,
        }

    mean_sel = sum(per_query) / len(per_query)
    return {
        "num_decode_steps": len(per_query),
        "mean_selected_tokens": mean_sel,
        "mean_selected_ratio": mean_sel / kv_len,
        "min_selected_tokens_per_query": min(per_query),
        "max_selected_tokens_per_query": max(per_query),
        "min_head_ratio": min(all_head_counts) / kv_len,
        "max_head_ratio": max(all_head_counts) / kv_len,
        "kv_len": kv_len,
        "per_step_selected": per_query,
    }


@torch.inference_mode()
def run_one(
    model,
    tokenizer,
    context: str,
    question: str,
    top_p: float,
    quantize_interval: int,
    max_gen: int,
    max_context_tokens: int,
) -> dict:
    from rabitqcache.pyimpl import enable_sparse_attention
    from rabitqcache.pyimpl.attention import reset_sparse_config, local_state
    from rabitqcache.pyimpl.rabitq import reset_rabitq_state

    reset_rabitq_state()
    reset_sparse_config()
    # local_state is shared; ensure clean
    local_state.arg_set = False

    cfg = make_algo_config(top_p, quantize_interval)
    budget_info, score_info = enable_sparse_attention(
        model, cfg, enable_budget_info=True, enable_score_info=True
    )

    # transformers>=4.5x: (1) dropped num_heads attrs; (2) decoder expects 2-tuple
    # return (cache mutated in-place). Re-bind every run because enable_sparse_attention
    # replaces module.forward.
    from transformers.models.llama.modeling_llama import LlamaAttention
    from rabitqcache.pyimpl.attention import attention_forward as _attn_fwd
    import types as _types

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
        q_ids = q_inp.input_ids[:, 1:]  # drop bos
    else:
        q_ids = torch.empty((1, 0), dtype=torch.long, device=input_device)

    # Prefill
    out = model(input_ids=inp.input_ids, past_key_values=None, use_cache=True)
    past = out.past_key_values
    # Consume question tokens one-by-one (decode-style, like LongBench/pred.py)
    for tid in q_ids[0]:
        out = model(
            input_ids=tid.unsqueeze(0).unsqueeze(0),
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values

    # Generation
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

    # True KV length at last step
    try:
        kv_len = past.get_seq_length()
    except Exception:
        kv_len = past[0][0].shape[2]

    stats = summarize_budget(budget_info, kv_len)
    text = tokenizer.decode(gen, skip_special_tokens=True)
    stats.update(
        {
            "top_p": top_p,
            "quantize_interval": quantize_interval,
            "num_gen_tokens": len(gen),
            "prefill_tokens": int(inp.input_ids.shape[-1]),
            "question_tokens": int(q_ids.shape[-1]),
            "pred_text": text[:200],
            "mean_score_sum": float(score_info.get_total_avg_score())
            if score_info._min_sum
            else None,
        }
    )
    budget_info.reset()
    score_info.reset()
    reset_rabitq_state()
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/home/zijie/models/Llama-3.2-1B-Instruct")
    parser.add_argument("--model-name", default="Llama-3.2-1B-Instruct")
    parser.add_argument("--task", default="hotpotqa")
    parser.add_argument("--sample-index", type=int, default=-1, help="-1 = auto pick mid-length")
    parser.add_argument("--target-length-min", type=int, default=4000)
    parser.add_argument("--target-length-max", type=int, default=8000)
    parser.add_argument("--topps", type=str, default="0.65,0.70,0.75,0.80,0.85,0.95")
    parser.add_argument("--quantize-interval", type=int, default=128)
    parser.add_argument("--max-gen", type=int, default=16)
    parser.add_argument("--max-context-tokens", type=int, default=8192)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--out",
        default=str(REPO / "benchmark_out" / "kv_ratio_topp" / "result.json"),
    )
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    torch.cuda.set_device(args.gpu)

    _mock_optional_deps()

    prompt_path = REPO / "benchmark/LongBench/config/dataset2prompt.json"
    prompt_format = json.load(open(prompt_path))[args.task]

    ds = load_longbench_task(args.task)
    if args.sample_index >= 0:
        idx = args.sample_index
    else:
        cands = [
            i
            for i in range(len(ds))
            if args.target_length_min <= ds[i]["length"] <= args.target_length_max
        ]
        if not cands:
            cands = list(range(len(ds)))
        idx = cands[len(cands) // 2]
    sample = ds[idx]
    print(
        f"Sample task={args.task} idx={idx} dataset_length={sample['length']} "
        f"id={sample.get('_id')}",
        flush=True,
    )

    print(f"Loading model from {args.model_path} on cuda:{args.gpu} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        device_map={"": f"cuda:{args.gpu}"},
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.eval()

    context, question = build_prompt(
        tokenizer, sample, args.task, prompt_format, args.model_name
    )

    topps = [float(x) for x in args.topps.split(",") if x.strip()]
    results = []
    for p in topps:
        print(f"\n=== top_p={p} ===", flush=True)
        torch.cuda.empty_cache()
        st = run_one(
            model,
            tokenizer,
            context,
            question,
            top_p=p,
            quantize_interval=args.quantize_interval,
            max_gen=args.max_gen,
            max_context_tokens=args.max_context_tokens,
        )
        results.append(st)
        print(
            f"kv_len={st['kv_len']} gen={st['num_gen_tokens']} steps={st['num_decode_steps']} "
            f"mean_selected={st['mean_selected_tokens']:.1f} "
            f"ratio={st['mean_selected_ratio']*100:.2f}% "
            f"head_ratio=[{st['min_head_ratio']*100:.2f}%, {st['max_head_ratio']*100:.2f}%] "
            f"pred={st['pred_text']!r}",
            flush=True,
        )

    out = {
        "model": args.model_name,
        "model_path": args.model_path,
        "task": args.task,
        "sample_index": idx,
        "sample_id": sample.get("_id"),
        "dataset_length": sample["length"],
        "quantize_interval": args.quantize_interval,
        "max_gen": args.max_gen,
        "max_context_tokens": args.max_context_tokens,
        "results": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}", flush=True)

    # Compact table
    print("\n| top_p | mean selected | ratio | min head | max head | kv_len |")
    print("|------:|--------------:|------:|---------:|---------:|------:|")
    for st in results:
        print(
            f"| {st['top_p']:.2f} | {st['mean_selected_tokens']:.1f} | "
            f"{st['mean_selected_ratio']*100:.2f}% | "
            f"{st['min_head_ratio']*100:.2f}% | {st['max_head_ratio']*100:.2f}% | "
            f"{st['kv_len']} |"
        )


if __name__ == "__main__":
    main()
