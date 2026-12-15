#!/usr/bin/env python3
"""A policy `scripts/c1_reach_ppo.py` saved (policy.pt) as the parameters `reach_ppo --init` reads (binary64, in
lib/rl/ppo.cho's order), so that training begun with torch goes on without it. Each float32 is widened exactly.

    python3 scripts/c2_convert.py <policy.pt> <out.f64>

A migration helper: it is the one place that still reads torch's file, and nothing of the package calls it."""
import sys
import numpy as np
import torch

state = torch.load(sys.argv[1])
keys = ["0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"]
parts = [state["pi"][k] for k in keys] + [state["log_std"]] + [state["vf"][k] for k in keys]
flat = np.concatenate([p.detach().double().numpy().reshape(-1) for p in parts])
n_in = state["pi"]["0.weight"].shape[1]
assert n_in in (8, 13) and len(flat) == 2 * (64 * n_in + 64 + 64 * 64 + 64) + 5 * 64 + 5 + 5 + 64 + 1, (n_in, len(flat))
flat.astype("<f8").tofile(sys.argv[2])
print("inputs %d parameters %d" % (n_in, len(flat)))
