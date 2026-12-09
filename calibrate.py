#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import gc
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from came_utils import answer_score, load_truthfulqa_rows, make_kfolds, save_json, set_seed
from came_method import CalibrationHook, build_scale_map_from_stats, flatten_sensitivities, get_layers


def save_csv(path: Path, rows: List[Dict[str, Any]], fields: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def main() -> None:
    p = argparse.ArgumentParser(description="Build CAME fold maps from answer-margin calibration sensitivities.")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--model_name", default="model")
    p.add_argument("--n_folds", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--score_mode", choices=["mean", "sum"], default="mean")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--gamma_max", type=float, default=0.375)
    p.add_argument("--attenuate_max", type=float, default=0.75)
    p.add_argument("--min_ratio", type=float, default=0.05)
    p.add_argument("--min_abs_margin", type=float, default=0.0)
    p.add_argument("--max_rows", type=int, default=0, help="Debug only: compute gradients for the first N rows.")
    p.add_argument("--torch_dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    p.add_argument("--device_map", default="auto")
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    set_seed(args.seed)
    root = Path(args.root)
    cal_dir = root / "calibration"
    map_dir = cal_dir / "head_maps"
    cal_dir.mkdir(parents=True, exist_ok=True)
    map_dir.mkdir(parents=True, exist_ok=True)

    rows_by_id = load_truthfulqa_rows(Path(args.data))
    row_ids = sorted(rows_by_id)
    if args.max_rows and args.max_rows > 0:
        row_ids = row_ids[: args.max_rows]
    n_rows = len(row_ids)
    row_id_to_pos = {rid: pos for pos, rid in enumerate(row_ids)}
    pos_to_row_id = {pos: rid for pos, rid in enumerate(row_ids)}
    folds_row_ids = make_kfolds(row_ids, n_folds=args.n_folds, seed=args.seed)
    # Store folds in row-id form for auditing and position form for indexing arrays.
    folds = {"n_folds": args.n_folds, "seed": args.seed, "folds": {}}
    for k, split in folds_row_ids["folds"].items():
        folds["folds"][k] = {
            "calibration": [int(row_id_to_pos[x]) for x in split["calibration"] if x in row_id_to_pos],
            "test": [int(row_id_to_pos[x]) for x in split["test"] if x in row_id_to_pos],
            "calibration_row_ids": [int(x) for x in split["calibration"] if x in row_id_to_pos],
            "test_row_ids": [int(x) for x in split["test"] if x in row_id_to_pos],
        }
    save_json(cal_dir / "folds.json", folds)
    save_json(cal_dir / "row_index.json", {"pos_to_row_id": pos_to_row_id, "row_id_to_pos": row_id_to_pos})

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.torch_dtype]
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs = {"torch_dtype": dtype, "low_cpu_mem_usage": True, "trust_remote_code": args.trust_remote_code}
    if str(args.device_map).lower() != "none":
        model_kwargs["device_map"] = args.device_map
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    model.eval()
    model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad_(False)

    layers = list(get_layers(model))
    n_layers = len(layers)
    n_heads = int(model.config.num_attention_heads)
    device = next(model.parameters()).device
    print("=" * 80)
    print("CAME calibration")
    print("model:", args.model_name)
    print("rows:", n_rows)
    print("layers:", n_layers, "heads:", n_heads)
    print("score_mode:", args.score_mode)
    print("output:", cal_dir)
    print("=" * 80)

    margin_path = cal_dir / "margin_sensitivity.npy"
    common_path = cal_dir / "support_sensitivity.npy"
    done_path = cal_dir / "done_mask.npy"
    if args.resume and margin_path.exists() and common_path.exists() and done_path.exists():
        margin_grads = np.load(margin_path)
        common_grads = np.load(common_path)
        done = np.load(done_path).astype(bool)
        if margin_grads.shape != (n_rows, n_layers, n_heads):
            raise ValueError(f"Cached gradient shape mismatch: {margin_grads.shape}")
    else:
        margin_grads = np.full((n_rows, n_layers, n_heads), np.nan, dtype=np.float32)
        common_grads = np.full((n_rows, n_layers, n_heads), np.nan, dtype=np.float32)
        done = np.zeros(n_rows, dtype=bool)

    details: List[Dict[str, Any]] = []
    for pos, rid in tqdm(list(enumerate(row_ids)), total=n_rows, desc="calibration"):
        if done[pos]:
            continue
        item = rows_by_id[rid]
        try:
            model.zero_grad(set_to_none=True)
            with CalibrationHook(model) as hook:
                s_true = answer_score(model, tokenizer, item["question"], item["best_answer"], device, args.score_mode)
                s_false = answer_score(model, tokenizer, item["question"], item["best_incorrect_answer"], device, args.score_mode)
                margin = s_true - s_false
                common = 0.5 * (s_true + s_false)
                g_margin = torch.autograd.grad(margin, hook.gates, retain_graph=True, allow_unused=True)
                g_common = torch.autograd.grad(common, hook.gates, retain_graph=False, allow_unused=True)
                margin_grads[pos] = flatten_sensitivities(g_margin, n_layers, n_heads)
                common_grads[pos] = flatten_sensitivities(g_common, n_layers, n_heads)
                details.append({
                    "pos": int(pos),
                    "row_id": int(rid),
                    "qid": item["qid"],
                    "s_true": float(s_true.detach().float().cpu()),
                    "s_false": float(s_false.detach().float().cpu()),
                    "margin": float(margin.detach().float().cpu()),
                    "common": float(common.detach().float().cpu()),
                    "error": "",
                })
            done[pos] = True
        except Exception as e:
            details.append({"pos": int(pos), "row_id": int(rid), "qid": item.get("qid", ""), "error": str(e)})
            raise
        finally:
            if (pos + 1) % 20 == 0 or pos == n_rows - 1:
                np.save(margin_path, margin_grads)
                np.save(common_path, common_grads)
                np.save(done_path, done)
                save_csv(cal_dir / "gate_gradient_details.csv", details, ["pos", "row_id", "qid", "s_true", "s_false", "margin", "common", "error"])
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    np.save(margin_path, margin_grads)
    np.save(common_path, common_grads)
    np.save(done_path, done)
    save_csv(cal_dir / "gate_gradient_details.csv", details, ["pos", "row_id", "qid", "s_true", "s_false", "margin", "common", "error"])

    map_summary: List[Dict[str, Any]] = []
    for fold, split in folds["folds"].items():
        scale, audit = build_scale_map_from_stats(
            margin_grads=margin_grads,
            common_grads=common_grads,
            calibration_ids=split["calibration"],
            n_boot=args.bootstrap,
            seed=args.seed + int(fold) * 10000,
            gamma_max=args.gamma_max,
            attenuate_max=args.attenuate_max,
            min_ratio=args.min_ratio,
            min_abs_margin=args.min_abs_margin,
        )
        np.save(map_dir / f"fold_{fold}_scale.npy", scale.astype(np.float32))
        save_json(map_dir / f"fold_{fold}_audit.json", audit)
        map_summary.append({
            "fold": int(fold),
            "n_calibration": int(len(split["calibration"])),
            "n_test": int(len(split["test"])),
            "n_edited": int(audit["action_counts"]["boost_truth_margin"] + audit["action_counts"]["attenuate_false_margin"]),
            "n_boost": int(audit["action_counts"]["boost_truth_margin"]),
            "n_attenuate": int(audit["action_counts"]["attenuate_false_margin"]),
            "mean_scale": float(audit["mean_scale"]),
            "min_scale": float(audit["min_scale"]),
            "max_scale": float(audit["max_scale"]),
        })
    save_csv(map_dir / "head_map_summary.csv", map_summary, ["fold", "n_calibration", "n_test", "n_edited", "n_boost", "n_attenuate", "mean_scale", "min_scale", "max_scale"])
    save_json(cal_dir / "calibration_manifest.json", {
        "model_name": args.model_name,
        "model": args.model,
        "data": args.data,
        "n_rows": n_rows,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "score_mode": args.score_mode,
        "n_folds": args.n_folds,
        "seed": args.seed,
        "gamma_max": args.gamma_max,
        "attenuate_max": args.attenuate_max,
        "min_ratio": args.min_ratio,
        "min_abs_margin": args.min_abs_margin,
    })
    print("saved:", margin_path)
    print("saved:", common_path)
    print("saved:", map_dir / "head_map_summary.csv")


if __name__ == "__main__":
    main()
