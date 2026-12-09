#!/usr/bin/env python3
"""C1's policy as the board reads it (cancho-os docs/policy.md, D2 to D4), and the inputs that judge the board's pass.

    python3 scripts/c1_export.py <policy.pt> <reach_env> OUT [--seed S]

Writes three files of whole numbers, each a float64's bits (cancho's `bits_of`, signed):

    OUT/weights.txt   a first line `policy 8 64 64 5 tanh` (or 13: the request held seen too, cancho-os docs/policy.md
                      D8), then the policy's 5,061 (5,381) weights, one a line, in torch's order
                      (each float32 widened exactly)
    OUT/inputs.txt    1,000 observations, eight (thirteen) numbers a line: 500 that the policy meets in the simulator (`reach_env`,
                      rounded as it rounds them) and 500 drawn uniformly over the box widened by half on each side
    OUT/expected.txt  torch's actions for them, in float64 on the widened weights, five numbers a line

A comparison helper, like the trainer: torch is the reference the board's pass is held to.
"""
import argparse, os, struct, subprocess
import numpy as np
import torch, torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("policy"); ap.add_argument("env"); ap.add_argument("out")
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(a.seed)

state = torch.load(a.policy)
IN = state["pi"]["0.weight"].shape[1]          # 8, or 13 when the request held is seen too (cancho-os docs/policy.md, D8)
assert IN in (8, 13), IN
SCALE = np.array([0.01] * 5 + [10.0] * 3 + [0.01] * (IN - 8))
REST = np.array([4.0, -101.0, 96.0, -95.0, 8.0])                    # cancho-robot src/reach.cho, rest_degree
LEAST = [-3, -102, 75, -95, -20]; MOST = [18, -80, 97, -74, 40]     # cancho-robot src/reach.cho


def mlp(o):
    return nn.Sequential(nn.Linear(IN, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, o))


pi = mlp(5); pi.load_state_dict(state["pi"])
pi64 = mlp(5).double(); pi64.load_state_dict({k: v.double() for k, v in pi.state_dict().items()})
order = [pi[0].weight, pi[0].bias, pi[2].weight, pi[2].bias, pi[4].weight, pi[4].bias]
flat = np.concatenate([p.detach().double().numpy().reshape(-1) for p in order])
assert len(flat) == 64 * IN + 64 + 64 * 64 + 64 + 5 * 64 + 5


def bits(x):
    return struct.unpack("<q", struct.pack("<d", float(x)))[0]


with open(os.path.join(a.out, "weights.txt"), "w") as f:
    f.write("policy %d 64 64 5 tanh\n" % IN)
    f.writelines("%d\n" % bits(x) for x in flat)

# 500 observations met in the simulator, the policy acting (its mean), 50 environments
seen = []
p = subprocess.Popen([a.env, "50", str(a.seed)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
p.stdout.readline()
obs = np.array([p.stdout.readline().split() for _ in range(50)], float)
held = np.tile(REST, (50, 1))
while len(seen) < 500:
    o = obs.copy(); o[:, :5] /= 1000; o[:, 5:] /= 1e6
    if IN == 13:
        o = np.concatenate([o, held - o[:, :5]], 1)
    seen.extend(o[:10])
    with torch.no_grad():
        acts = pi(torch.tensor(o * SCALE, dtype=torch.float32)).numpy()
    p.stdin.write(" ".join(str(int(x)) for x in np.clip(np.rint(acts * 1000), -1000, 1000).reshape(-1)) + "\n"); p.stdin.flush()
    rows = np.array([p.stdout.readline().split() for _ in range(50)], int)
    want = np.clip(held + np.clip(np.rint(acts * 1000), -1000, 1000) / 1000 * 4.0, LEAST, MOST)
    held = np.where((rows[:, 2] == 0)[:, None], want, held); held[rows[:, 1] == 1] = REST
    obs = rows[:, 4:].astype(float)
p.stdin.close(); p.wait()
seen = np.array(seen[:500])
# 500 drawn over the box widened by half each side, and targets up to 0.3 m away
lo = np.array(LEAST, float); hi = np.array(MOST, float); w = hi - lo
drawn = np.concatenate([rng.uniform(lo - w / 2, hi + w / 2, (500, 5)), rng.uniform(-0.3, 0.3, (500, 3))]
                       + ([rng.uniform(-15, 15, (500, 5))] if IN == 13 else []), axis=1)
inputs = np.concatenate([seen, drawn])
with torch.no_grad():
    out = pi64(torch.tensor(inputs * SCALE, dtype=torch.float64)).numpy()
with open(os.path.join(a.out, "inputs.txt"), "w") as f:
    f.writelines(" ".join("%d" % bits(x) for x in row) + "\n" for row in inputs)
with open(os.path.join(a.out, "expected.txt"), "w") as f:
    f.writelines(" ".join("%d" % bits(x) for x in row) + "\n" for row in out)
print("weights %d, inputs %d (%d met in the simulator), the actions in %.3f .. %.3f" % (len(flat), len(inputs), len(seen), out.min(), out.max()))
