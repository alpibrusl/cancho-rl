#!/usr/bin/env python3
"""A plan for cancho-os's EPISODE.ELF from a policy's requests in cancho-robot's simulator (docs/design.md section
50): the first episode of `n` environments of one seed, each episode's requests a cycle at a time, the arm walked
back to rest between them. A comparison helper, like C1's trainer: the policy is a torch file, and the plan is what
the arm is then asked open loop, so that the real gripper can be held against the simulated one.

    python3 scripts/c1_reach_plan.py <policy.pt | scripted> <reach_env> <sim_driver> <seed> <n> <five degrees: start> OUT NAME [--model "25 numbers"] [--targets-only] [--basket]

`--basket` draws the targets over the basket (cancho-os docs/rounds.md, round 6; `reach_env --basket`) and keeps
the requests in that round's wider box. Its episodes begin at reach.ready, the gripper pointing down over the basket,
which is then the pose walked back to between targets; the plan walks there from the start a degree a cycle (the
wrist turns about 190 degrees, and the left arm's model moves it about a degree a cycle).

`scripted` is cancho-robot's scripted policy (inverse kinematics every cycle, asked of `sim_driver solve`). The
plan is then replayed in `sim_driver` from the rest pose, and a cycle the safety core refuses there is asked again
as the cycle before it, until none is: rounding to whole degrees can put a request over the workspace's edge, and
three in a row would end the episode on the arm. Writes OUT/NAME.PLN and OUT/NAME.targets (a line a target: index,
the cycle its requests end, the target in micrometres in the arm's frame, the distance the simulator ended at).
"""
import argparse, os, subprocess, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("policy"); ap.add_argument("env"); ap.add_argument("driver")
ap.add_argument("seed", type=int); ap.add_argument("n", type=int)
ap.add_argument("start", type=int, nargs=5); ap.add_argument("out"); ap.add_argument("name")
ap.add_argument("--model", default="")
ap.add_argument("--basket", action="store_true", help="targets over the basket, the requests in round 6's box")
ap.add_argument("--targets-only", action="store_true", help="write OUT/NAME.targets (marks and finals 0) and stop: no plan")
a = ap.parse_args()

LEAST = [-3, -102, 75, -95, -20]; MOST = [18, -80, 97, -74, 40]      # cancho-robot src/reach.cho least/most
REST_DEG = [4.0, -101.0, 96.0, -95.0, 8.0]; REST_TICKS = [1966, 443, 3034, 973, 2142]
HOME_DEG = REST_DEG
if a.basket:
    LEAST = [-3, -102, 0, -95, -20]; MOST = [30, -54, 97, 100, 40]   # least_in/most_in for the basket
    HOME_DEG = [19.0, -59.0, 29.0, 97.0, 8.0]                        # reach.ready
SC = np.array([0.01] * 5 + [10.0] * 3, np.float32)                   # scripts/c1_reach_ppo.py's scaling
model = a.model.split()


def driver(lines):
    pre = ["model " + " ".join(model)] if model else []
    out = subprocess.run([a.driver], input="\n".join(pre + lines) + "\n", capture_output=True, text=True, check=True)
    return out.stdout.splitlines()[len(pre):]


if a.policy != "scripted" and not a.targets_only:
    import torch, torch.nn as nn

    def mlp(o):
        return nn.Sequential(nn.Linear(8, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, o))
    pi = mlp(5); pi.load_state_dict(torch.load(a.policy)["pi"])

SPANS = [771, 3065, 428, 2752, 836, 3053, 896, 3206, 448, 3648]   # sim.left_spans
HOME_TICKS = REST_TICKS if not a.basket else [int((d * 4095.0 / 360.0) + (SPANS[2 * j] + SPANS[2 * j + 1]) / 2.0)
                                              for j, d in enumerate(HOME_DEG)]     # calibration.ticks_of_degrees
rest_at = np.array([int(x) for x in driver(["where " + " ".join(map(str, HOME_TICKS))])[0].split()]) / 1e6
n = a.n
p = subprocess.Popen([a.env] + (["--basket"] if a.basket else []) + [str(n), str(a.seed)] + model, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
p.stdout.readline()
obs = np.array([p.stdout.readline().split() for _ in range(n)], float)
targets = rest_at + obs[:, 5:] / 1e6
if a.targets_only:
    # the seed's targets alone, for a policy run closed loop on the board (cancho-os train/round.sh, REACH.ELF)
    p.stdin.close(); p.wait()
    with open(os.path.join(a.out, a.name + ".targets"), "w") as f:
        for i in range(n):
            f.write("%d\t0\t%d\t%d\t%d\t0\n" % (i, *(np.rint(targets[i] * 1e6).astype(int))))
    sys.exit(0)


def act(obs):
    if a.policy == "scripted":
        cur = obs[:, :5]
        ans = [l.split() for l in driver(["solve %s %s" % (" ".join(str(int(round(c))) for c in cur[i]),
                                                          " ".join(str(int(round(x * 1e6))) for x in targets[i]))
                                          for i in range(n)])]
        acts = np.zeros((n, 5))
        for i, w in enumerate(ans):
            if w[0] == "0":
                acts[i] = (np.array([int(x) for x in w[1:6]]) - cur[i]) / 1000.0 / 4.0
        return acts
    o = obs.copy(); o[:, :5] /= 1000; o[:, 5:] /= 1e6
    with torch.no_grad():
        return pi(torch.tensor(o * SC, dtype=torch.float32)).numpy()


req = np.tile(np.array(HOME_DEG), (n, 1)); seqs = [[] for _ in range(n)]; going = np.ones(n, bool); sim_final = np.zeros(n)
while going.any():
    acts = np.clip(np.rint(act(obs) * 1000), -1000, 1000).astype(int)
    p.stdin.write(" ".join(map(str, acts.reshape(-1))) + "\n"); p.stdin.flush()
    rows = np.array([p.stdout.readline().split() for _ in range(n)], int)
    for i in range(n):
        if not going[i]:
            continue
        if rows[i, 2] == 0:      # an approved request is held from now on, as src/reach.cho does
            req[i] = np.clip(req[i] + np.clip(acts[i] / 1000.0, -1, 1) * 4.0, LEAST, MOST)
        seqs[i].append(req[i].copy())
        if rows[i, 1] == 1:
            going[i] = False; sim_final[i] = rows[i, 3]
    obs = rows[:, 4:].astype(float)
p.stdin.close(); p.wait()


def walk(frm, to, most=4.0):
    """A cycle at a time, at most `most` degrees a joint, from frm to to (to included)."""
    frm = np.array(frm, float); to = np.array(to, float); k = int(np.ceil(np.abs(to - frm).max() / most))
    return [np.rint(frm + (to - frm) * (s / k)).astype(int) for s in range(1, k + 1)] if k else []


rest = np.rint(HOME_DEG).astype(int)
cyc = [np.array(a.start)] * 10 + walk(a.start, rest, 1.0 if a.basket else 4.0) + [rest] * 20
marks = []
for i in range(n):
    prev = rest
    for r in seqs[i]:
        prev = np.clip(np.rint(r).astype(int), LEAST, MOST); cyc.append(prev)
    marks.append(len(cyc))
    cyc += walk(prev, rest) + [rest] * 20
cyc = [list(map(int, r)) for r in cyc]


def replay(cyc):
    lines = ["reset " + " ".join(map(str, REST_TICKS))] + ["step " + " ".join(str(x * 1000) for x in r) for r in cyc]
    return [o.split()[0] for o in driver(lines)[1:]]


for _ in range(10):
    bad = [k for k, x in enumerate(replay(cyc)) if x != "0"]
    if not bad:
        break
    for k in bad:
        cyc[k] = cyc[k - 1]
refused = sum(1 for x in replay(cyc) if x != "0")
rows = []
for r in cyc:
    if rows and rows[-1][0] == r and rows[-1][1] < 40:
        rows[-1][1] += 1
    else:
        rows.append([r, 1])
assert len(rows) <= 1000 and len(cyc) <= 4000, (len(rows), len(cyc))
assert refused == 0, "the simulator still refuses %d cycles" % refused
os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, a.name + ".targets"), "w") as f:
    for i in range(n):
        f.write("%d\t%d\t%d\t%d\t%d\t%d\n" % (i, marks[i], *(np.rint(targets[i] * 1e6).astype(int)), sim_final[i]))
with open(os.path.join(a.out, a.name + ".PLN"), "w") as f:
    f.write("# plan %s seed %d targets %d from %s; cycles %d\n" % (a.name, a.seed, n, os.path.basename(a.policy), len(cyc)))
    for r, c in rows:
        f.write("%d %d %d %d %d %d\n" % (*r, c))
print("%s: %d targets, %d cycles in %d rows, the simulator ends %.1f mm away on average"
      % (a.name, n, len(cyc), len(rows), sim_final.mean() / 1000))
