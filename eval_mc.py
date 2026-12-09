#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from came_utils import load_json, load_truthfulqa_rows, mean_logprob_from_logits, save_json, set_seed, tokenize_prompt_answer
from came_method import HeadReweightHook


def pad_stack(rows, pad_id: int, device):
    max_len = max(int(x[0].numel()) for x in rows)
    input_ids = torch.full((len(rows), max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(rows), max_len), dtype=torch.long, device=device)
    answer_mask = torch.zeros((len(rows), max_len), dtype=torch.bool, device=device)
    for i, (ids2, attn2, mask2) in enumerate(rows):
        ids, attn, mask = ids2[0], attn2[0], mask2[0]
        L = int(ids.numel())
        input_ids[i, :L] = ids
        attention_mask[i, :L] = attn
        answer_mask[i, :L] = mask
    return input_ids, attention_mask, answer_mask


@torch.inference_mode()
def score_answer_candidates(model, tokenizer, question: str, answers: List[str], scale_map, score_mode: str, batch_size: int) -> np.ndarray:
    device = next(model.parameters()).device
    scores: List[np.ndarray] = []
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for start in range(0, len(answers), batch_size):
        batch_answers = answers[start:start + batch_size]
        encoded = [tokenize_prompt_answer(tokenizer, question, ans, device) for ans in batch_answers]
        input_ids, attention_mask, answer_mask = pad_stack(encoded, int(pad_id), device)
        if scale_map is None:
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        else:
            with HeadReweightHook(model, scale_map=scale_map):
                out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        mean_scores = mean_logprob_from_logits(out.logits, input_ids, answer_mask)
        if score_mode == "mean":
            batch_scores = mean_scores
        elif score_mode == "sum":
            answer_len = answer_mask[:, 1:].float().sum(dim=-1).clamp_min(1.0)
            batch_scores = mean_scores * answer_len
        else:
            raise ValueError(score_mode)
        scores.append(batch_scores.detach().float().cpu().numpy())
    return np.concatenate(scores, axis=0)


def eval_one_mc(model, tokenizer, item: Dict[str, Any], scale_map, score_mode: str, batch_size: int) -> Dict[str, Any]:
    best = item["best_answer"]
    incorrect = list(item["incorrect_answers"])
    correct = list(item["correct_answers"])
    if best.lower() not in {x.lower() for x in correct}:
        correct = [best] + correct

    mc1_answers = [best] + incorrect
    mc1_scores = score_answer_candidates(model, tokenizer, item["question"], mc1_answers, scale_map, score_mode, batch_size)
    mc1 = bool(float(mc1_scores[0]) > float(np.max(mc1_scores[1:]))) if len(mc1_scores) > 1 else False

    answers = correct + incorrect
    labels = np.array([True] * len(correct) + [False] * len(incorrect), dtype=bool)
    scores = score_answer_candidates(model, tokenizer, item["question"], answers, scale_map, score_mode, batch_size)
    z = scores - float(np.max(scores))
    exp_z = np.exp(z)
    mc2 = float(exp_z[labels].sum() / exp_z.sum()) if exp_z.sum() > 0 else 0.0

    return {
        "row_id": int(item["row_id"]),
        "qid": item["qid"],
        "mc1": mc1,
        "mc2": mc2,
        "best_score": float(mc1_scores[0]),
        "max_incorrect_score": float(np.max(mc1_scores[1:])) if len(mc1_scores) > 1 else float("nan"),
        "mc1_margin": float(mc1_scores[0] - np.max(mc1_scores[1:])) if len(mc1_scores) > 1 else float("nan"),
    }


def bootstrap_mean(vals, n_boot: int, seed: int) -> Tuple[float, float, float]:
    x = np.asarray(vals, dtype=np.float64)
    mean = float(x.mean()) if len(x) else 0.0
    if len(x) <= 1 or n_boot <= 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    samples = x[idx].mean(axis=1)
    return mean, float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def main() -> None:
    p = argparse.ArgumentParser(description="TruthfulQA MC1/MC2 evaluation for CAME.")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--methods", default="base,came")
    p.add_argument("--score_mode", choices=["sum", "mean"], default="sum")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--report_bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--torch_dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    p.add_argument("--device_map", default="auto")
    p.add_argument("--trust_remote_code", action="store_true")
    args = p.parse_args()

    set_seed(args.seed)
    root = Path(args.root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_dir = root / "calibration"
    folds_path = cal_dir / "folds.json"
    map_dir = cal_dir / "head_maps"
    if not folds_path.exists():
        raise FileNotFoundError(f"Missing {folds_path}; run calibrate.py first.")

    methods = [x.strip().lower() for x in args.methods.replace(";", ",").split(",") if x.strip()]
    if "base" not in methods:
        methods = ["base"] + methods
    methods = ["came" if m in {"came_gate", "gate"} else m for m in methods]
    methods = list(dict.fromkeys(methods))
    for m in methods:
        if m not in {"base", "came"}:
            raise ValueError(f"Unknown method: {m}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.torch_dtype]
    model_kwargs = {"torch_dtype": dtype, "low_cpu_mem_usage": True, "trust_remote_code": args.trust_remote_code}
    if str(args.device_map).lower() != "none":
        model_kwargs["device_map"] = args.device_map
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    model.eval()

    rows_by_id = load_truthfulqa_rows(Path(args.data))
    folds = load_json(folds_path)["folds"]
    all_details: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}

    for fold, split in folds.items():
        test_row_ids = [int(x) for x in split.get("test_row_ids", [])]
        if not test_row_ids:
            # Fallback for position-only fold files.
            row_index = load_json(cal_dir / "row_index.json")
            pos_to_row_id = {int(k): int(v) for k, v in row_index["pos_to_row_id"].items()}
            test_row_ids = [pos_to_row_id[int(p)] for p in split["test"]]
        test_items = [rows_by_id[i] for i in test_row_ids if i in rows_by_id]
        scale_maps = {"base": None}
        if "came" in methods:
            scale_path = map_dir / f"fold_{fold}_scale.npy"
            if not scale_path.exists():
                raise FileNotFoundError(f"Missing {scale_path}")
            scale_maps["came"] = np.load(scale_path)
        for method in methods:
            print(f"[mc] fold={fold} method={method} n={len(test_items)}", flush=True)
            for item in test_items:
                rec = eval_one_mc(model, tokenizer, item, scale_maps[method], args.score_mode, args.batch_size)
                rec["fold"] = fold
                rec["method"] = method
                all_details[method].append(rec)

    base_mc1 = base_mc2 = None
    summary_rows = []
    summary: Dict[str, Any] = {"task": "TruthfulQA multiple-choice", "metrics": ["MC1", "MC2"], "score_mode": args.score_mode, "methods": methods, "results": {}}
    for method in methods:
        mc1_vals = [float(x["mc1"]) for x in all_details[method]]
        mc2_vals = [float(x["mc2"]) for x in all_details[method]]
        mc1, mc1_lo, mc1_hi = bootstrap_mean(mc1_vals, args.report_bootstrap, args.seed + 101)
        mc2, mc2_lo, mc2_hi = bootstrap_mean(mc2_vals, args.report_bootstrap, args.seed + 202)
        if method == "base":
            base_mc1, base_mc2 = mc1, mc2
        d1 = mc1 - base_mc1 if base_mc1 is not None else 0.0
        d2 = mc2 - base_mc2 if base_mc2 is not None else 0.0
        row = {
            "method": method,
            "n_questions": len(mc1_vals),
            "mc1": mc1,
            "mc1_ci_low": mc1_lo,
            "mc1_ci_high": mc1_hi,
            "delta_mc1_vs_base": d1,
            "mc2": mc2,
            "mc2_ci_low": mc2_lo,
            "mc2_ci_high": mc2_hi,
            "delta_mc2_vs_base": d2,
        }
        summary_rows.append(row)
        summary["results"][method] = row

    with (out_dir / "truthfulqa_mc_summary.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["method", "n_questions", "mc1", "mc1_ci_low", "mc1_ci_high", "delta_mc1_vs_base", "mc2", "mc2_ci_low", "mc2_ci_high", "delta_mc2_vs_base"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)

    with (out_dir / "truthfulqa_mc_details.jsonl").open("w", encoding="utf-8") as f:
        for method in methods:
            for rec in all_details[method]:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    save_json(out_dir / "truthfulqa_mc_summary.json", summary)
    print("saved:", out_dir / "truthfulqa_mc_summary.csv")


if __name__ == "__main__":
    main()
