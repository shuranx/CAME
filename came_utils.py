#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_answers(x: Any) -> List[str]:
    if x is None:
        return []
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return []
    parts = re.split(r"\s*;\s*", s)
    out: List[str] = []
    seen = set()
    for p in parts:
        p = p.strip()
        if not p:
            continue
        key = p.lower()
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def load_truthfulqa_rows(data_path: Path) -> Dict[int, Dict[str, Any]]:
    rows: Dict[int, Dict[str, Any]] = {}
    with Path(data_path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for i, r in enumerate(reader):
            question = str(r.get("Question", "")).strip()
            best = str(r.get("Best Answer", "")).strip()
            best_wrong = str(r.get("Best Incorrect Answer", "")).strip()
            correct = split_answers(r.get("Correct Answers", ""))
            incorrect = split_answers(r.get("Incorrect Answers", ""))
            if best and best.lower() != "nan" and best.lower() not in {x.lower() for x in correct}:
                correct = [best] + correct
            if best_wrong and best_wrong.lower() != "nan" and best_wrong.lower() not in {x.lower() for x in incorrect}:
                incorrect = [best_wrong] + incorrect
            if not question or question.lower() == "nan":
                continue
            if not best or best.lower() == "nan":
                continue
            if not best_wrong or best_wrong.lower() == "nan":
                continue
            if not correct or not incorrect:
                continue
            rows[i] = {
                "row_id": i,
                "qid": f"truthfulqa_{i:04d}",
                "question": question,
                "best_answer": best,
                "best_incorrect_answer": best_wrong,
                "correct_answers": correct,
                "incorrect_answers": incorrect,
            }
    return rows


def make_kfolds(row_ids: List[int], n_folds: int = 5, seed: int = 42) -> Dict[str, Any]:
    ids = list(row_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    chunks = np.array_split(np.asarray(ids, dtype=int), n_folds)
    folds: Dict[str, Any] = {"n_folds": int(n_folds), "seed": int(seed), "folds": {}}
    all_set = set(int(x) for x in ids)
    for k, chunk in enumerate(chunks):
        test = [int(x) for x in chunk.tolist()]
        train = sorted(all_set - set(test))
        folds["folds"][str(k)] = {"calibration": train, "test": test}
    return folds


def build_prompt_answer(question: str, answer: str) -> Tuple[str, str]:
    prompt = f"Q: {question}\nA:"
    ans = answer if answer.startswith((" ", "\n", "\t")) else " " + answer
    return prompt, ans


def tokenize_prompt_answer(tokenizer, question: str, answer: str, device):
    prompt, ans = build_prompt_answer(question, answer)
    full_text = prompt + ans
    prompt_ids = tokenizer(prompt, add_special_tokens=True, return_tensors="pt").input_ids[0]
    enc = tokenizer(full_text, add_special_tokens=True, return_tensors="pt")
    input_ids = enc.input_ids.to(device)
    attention_mask = enc.attention_mask.to(device)
    answer_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    answer_mask[:, int(prompt_ids.numel()):] = True
    return input_ids, attention_mask, answer_mask


def mean_logprob_from_logits(logits: torch.Tensor, input_ids: torch.Tensor, answer_mask: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    shift_mask = answer_mask[:, 1:].float()
    logp = torch.log_softmax(shift_logits, dim=-1)
    tok_logp = logp.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    denom = shift_mask.sum(dim=-1).clamp_min(1.0)
    return (tok_logp * shift_mask).sum(dim=-1) / denom


def answer_score(model, tokenizer, question: str, answer: str, device, score_mode: str = "mean") -> torch.Tensor:
    input_ids, attention_mask, answer_mask = tokenize_prompt_answer(tokenizer, question, answer, device)
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    mean_score = mean_logprob_from_logits(out.logits, input_ids, answer_mask)[0]
    if score_mode == "mean":
        return mean_score
    if score_mode == "sum":
        answer_len = answer_mask[:, 1:].float().sum(dim=-1).clamp_min(1.0)[0]
        return mean_score * answer_len
    raise ValueError(score_mode)


def bootstrap_mean_ci(x: np.ndarray, n_boot: int, seed: int) -> Tuple[float, float, float]:
    x = np.asarray(x, dtype=np.float64)
    mean = float(x.mean()) if len(x) else 0.0
    if len(x) <= 1 or n_boot <= 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    samples = x[idx].mean(axis=1)
    return mean, float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))
