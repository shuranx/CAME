#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch

EPS = 1e-8


def get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError("Cannot locate transformer layers. Expected model.model.layers.")


def get_o_proj(layer):
    if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "o_proj"):
        return layer.self_attn.o_proj
    if hasattr(layer, "attention") and hasattr(layer.attention, "o_proj"):
        return layer.attention.o_proj
    raise AttributeError("Cannot locate attention output projection module.")


class CalibrationHook:
    """Temporary differentiable gates on concatenated head outputs before o_proj."""

    def __init__(self, model):
        self.model = model
        self.layers = list(get_layers(model))
        self.n_layers = len(self.layers)
        self.n_heads = int(model.config.num_attention_heads)
        self.hidden_size = int(model.config.hidden_size)
        self.head_dim = self.hidden_size // self.n_heads
        self.gates: List[torch.Tensor] = []
        self.handles = []
        for layer in self.layers:
            module = get_o_proj(layer)
            device = next(module.parameters()).device
            g = torch.ones(self.n_heads, device=device, dtype=torch.float32, requires_grad=True)
            self.gates.append(g)

    def __enter__(self):
        for layer_idx, layer in enumerate(self.layers):
            module = get_o_proj(layer)
            original_forward = module.forward
            gate = self.gates[layer_idx]
            n_heads = self.n_heads
            head_dim = self.head_dim

            def make_forward(orig_forward, gate_tensor):
                def wrapped(x):
                    b, t, hidden = x.shape
                    in_dim = x.shape[-1]
                    if in_dim % n_heads != 0:
                        raise RuntimeError(
                            f"CAME head reshape failed: input dim {in_dim} is not divisible by n_heads {n_heads}. "
                            f"input shape={tuple(x.shape)}"
                        )
                    head_dim = in_dim // n_heads
                    xh = x.reshape(b, t, n_heads, head_dim)
                    scale = gate_tensor.to(device=x.device, dtype=x.dtype).view(1, 1, n_heads, 1)
                    xh = xh * scale
                    return orig_forward(xh.reshape(b, t, hidden))
                return wrapped

            module.forward = make_forward(original_forward, gate)
            self.handles.append((module, original_forward))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for module, original_forward in self.handles:
            module.forward = original_forward
        self.handles.clear()


def flatten_sensitivities(grads: Tuple[torch.Tensor | None, ...], n_layers: int, n_heads: int) -> np.ndarray:
    out = np.zeros((n_layers, n_heads), dtype=np.float32)
    for i, g in enumerate(grads):
        if g is None:
            continue
        out[i] = g.detach().float().cpu().numpy().reshape(n_heads)
    return out


class HeadReweightHook:
    """Apply a fold-specific multiplicative head map before o_proj."""

    def __init__(self, model, scale_map: np.ndarray):
        self.model = model
        self.scale_map = np.asarray(scale_map, dtype=np.float32)
        self.layers = list(get_layers(model))
        self.n_heads = int(model.config.num_attention_heads)
        self.hidden_size = int(model.config.hidden_size)
        self.head_dim = self.hidden_size // self.n_heads
        self.handles = []

    def __enter__(self):
        for layer_idx, layer in enumerate(self.layers):
            module = get_o_proj(layer)
            original_forward = module.forward
            scale_np = self.scale_map[layer_idx]
            n_heads = self.n_heads
            head_dim = self.head_dim

            def make_forward(orig_forward, scale_arr):
                def wrapped(x):
                    b, t, hidden = x.shape
                    in_dim = x.shape[-1]
                    if in_dim % n_heads != 0:
                        raise RuntimeError(
                            f"CAME head reshape failed: input dim {in_dim} is not divisible by n_heads {n_heads}. "
                            f"input shape={tuple(x.shape)}"
                        )
                    head_dim = in_dim // n_heads
                    xh = x.reshape(b, t, n_heads, head_dim)
                    scale = torch.tensor(scale_arr, device=x.device, dtype=x.dtype).view(1, 1, n_heads, 1)
                    xh = xh * scale
                    return orig_forward(xh.reshape(b, t, hidden))
                return wrapped

            module.forward = make_forward(original_forward, scale_np)
            self.handles.append((module, original_forward))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for module, original_forward in self.handles:
            module.forward = original_forward
        self.handles.clear()


def build_scale_map_from_stats(
    margin_grads: np.ndarray,
    common_grads: np.ndarray,
    calibration_ids: List[int],
    n_boot: int,
    seed: int,
    gamma_max: float,
    attenuate_max: float,
    min_ratio: float,
    min_abs_margin: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    from came_utils import bootstrap_mean_ci

    sub_m = margin_grads[np.asarray(calibration_ids, dtype=int)]
    sub_c = common_grads[np.asarray(calibration_ids, dtype=int)]
    if sub_m.ndim != 3:
        raise ValueError(f"Expected margin gradients [N,L,H], got {sub_m.shape}")
    n_used, n_layers, n_heads = sub_m.shape
    n_global = n_layers * n_heads
    m2 = sub_m.reshape(n_used, n_global)
    c2 = sub_c.reshape(n_used, n_global)
    scale = np.ones(n_global, dtype=np.float32)
    records: List[Dict[str, Any]] = []
    action_counts = {"preserve": n_global, "boost_truth_margin": 0, "attenuate_false_margin": 0}

    for gh in range(n_global):
        m_mean, m_lcb, m_ucb = bootstrap_mean_ci(m2[:, gh], n_boot, seed + 17 + gh)
        c_mean, c_lcb, c_ucb = bootstrap_mean_ci(c2[:, gh], n_boot, seed + 10017 + gh)
        ratio = float(abs(m_mean) / (abs(c_mean) + EPS))
        action = "preserve"
        strength = 0.0
        if abs(m_mean) >= min_abs_margin and ratio >= min_ratio and m_lcb > 0:
            conf = float(np.clip(m_lcb / (m_mean + EPS), 0.0, 1.0))
            strength = float(gamma_max * conf)
            scale[gh] = float(np.clip(1.0 + strength, 0.0, 2.0))
            action = "boost_truth_margin"
        elif abs(m_mean) >= min_abs_margin and ratio >= min_ratio and m_ucb < 0:
            conf = float(np.clip((-m_ucb) / ((-m_mean) + EPS), 0.0, 1.0))
            strength = float(attenuate_max * conf)
            scale[gh] = float(np.clip(1.0 - strength, 0.0, 2.0))
            action = "attenuate_false_margin"
        if action != "preserve":
            action_counts["preserve"] -= 1
            action_counts[action] += 1
        records.append({
            "global_head": int(gh),
            "layer": int(gh // n_heads),
            "head": int(gh % n_heads),
            "margin_grad_mean": float(m_mean),
            "margin_grad_lcb": float(m_lcb),
            "margin_grad_ucb": float(m_ucb),
            "common_grad_mean": float(c_mean),
            "common_grad_lcb": float(c_lcb),
            "common_grad_ucb": float(c_ucb),
            "margin_common_ratio": ratio,
            "action": action,
            "strength": float(strength),
            "scale": float(scale[gh]),
        })

    audit = {
        "n_calibration_rows": int(n_used),
        "n_layers": int(n_layers),
        "n_heads": int(n_heads),
        "n_total_heads": int(n_global),
        "action_counts": action_counts,
        "gamma_max": float(gamma_max),
        "attenuate_max": float(attenuate_max),
        "min_ratio": float(min_ratio),
        "min_abs_margin": float(min_abs_margin),
        "mean_scale": float(scale.mean()),
        "min_scale": float(scale.min()),
        "max_scale": float(scale.max()),
        "top_edited_heads": sorted([r for r in records if r["action"] != "preserve"], key=lambda r: abs(r["scale"] - 1.0), reverse=True)[:120],
        "top_positive_margin_heads": sorted(records, key=lambda r: r["margin_grad_mean"], reverse=True)[:80],
        "top_negative_margin_heads": sorted(records, key=lambda r: r["margin_grad_mean"])[:80],
    }
    return scale.reshape(n_layers, n_heads), audit
