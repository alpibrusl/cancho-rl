#!/usr/bin/env python3
"""C1 (docs/design.md section 4b): a torch PPO reference on cancho-robot's first task, the left arm's gripper brought
to a point in the simulator. A comparison helper, never a dependency of the package: the environment is
cancho-robot's `reach_env` program (tools/reach_env.cho), driven over a pipe, and nothing of the task is written
here. What C2 must equal is this file's update; what the policy must beat is `reach scripted`.

    python3 scripts/c1_reach_ppo.py <reach_env binary> OUT --seed S [--updates N] [--envs E] [--model "25 numbers"]

`--models` trains on a family of models at once, the environments shared out evenly (one `reach_env` each); the
evaluation stays on `--model`, or the source's. A policy that does well on all of them is less tied to one fit.
`--init` starts from a policy already trained (cancho-os train/round.sh starts a round from the one before).
`--held` gives the policy five more inputs, the request each joint holds less its reading (cancho-os docs/policy.md,
D8); a policy of 8 inputs given to `--init` is grown, the new weights zero.
`--zone basket` draws every target over the basket the arm stands in, the gripper coming down on it from above, and
`--zone half` half there and half in stage 0's box (cancho-os docs/rounds.md, round 6; `reach_env --basket`/`--half`);
the evaluation is drawn the same way.
`--model` is passed to `reach_env` (a candidate joint model of the arm, five numbers a joint); without it the
environment uses the model in cancho-robot's source.

Training environments are seeded from 1,000,000 + 100,000 * S on; the evaluation is the first episode of 200
environments seeded 1, 1001 and 2001 on, the seeds cancho-robot's tests/reach_check.py scores its baselines on,
run with the policy's mean action. OUT gets `train.tsv` (one line an update) and `eval.txt` (one line a seed, as
`reach` prints it, and the parameters' count and the wall time). Prints the same.

The policy is a Gaussian over five numbers of -1 to 1 (the environment clips), a mean from two hidden layers of 64
tanh units and a log standard deviation that is a parameter of its own; the value is a separate network of the same
shape. A basket episode begins at reach.ready, the gripper already pointing down over the basket, and `--held`
tracks its request from there. The observation is scaled before the networks: joints by 1/100 per degree, the offset by 10 per metre.
"""
import argparse, os, subprocess, sys, time
import numpy as np
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("env"); ap.add_argument("out")
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--updates", type=int, default=150)
ap.add_argument("--envs", type=int, default=256)
ap.add_argument("--horizon", type=int, default=120)
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--minibatch", type=int, default=4096)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--gamma", type=float, default=0.99)
ap.add_argument("--lam", type=float, default=0.95)
ap.add_argument("--clip", type=float, default=0.2)
ap.add_argument("--entropy", type=float, default=0.0)
ap.add_argument("--model", default="")
ap.add_argument("--models", default="", help="a file of models, one a line: training is spread over them evenly")
ap.add_argument("--held", action="store_true", help="the policy sees the request each joint holds less its reading (13 inputs)")
ap.add_argument("--zone", default="stage0", choices=["stage0", "basket", "half"], help="where targets are drawn (round 6)")
ap.add_argument("--init", default="", help="a policy.pt to start from (its policy, spread and value), not from zero")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed); np.random.seed(a.seed)
torch.set_num_threads(4)

SCALE = np.array([0.01] * 5 + [10.0] * 3, dtype=np.float32)


class Env:
    """`reach_env <envs> <seed>` behind its pipe: whole numbers out, actions in thousandths in."""

    def __init__(self, envs, seed, model=None):
        self.n = envs
        # each environment's seed, as reach_env gives them: seed + i first, then the next not yet used as one ends
        self.seeds = seed + np.arange(envs); self.following = seed + envs
        flag = {"stage0": [], "basket": ["--basket"], "half": ["--half"]}[a.zone]
        self.p = subprocess.Popen([a.env] + flag + [str(envs), str(seed)] + (a.model if model is None else model).split(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1 << 20)
        head = self.p.stdout.readline().split()
        assert head[:2] == ["envs", str(envs)] and head[3] == "8" and head[5] == "5", head
        self.obs = self._rows(8)

    def _rows(self, k):
        rows = np.array([self.p.stdout.readline().split() for _ in range(self.n)], dtype=np.int64)
        assert rows.shape == (self.n, k), rows.shape
        return rows

    def observed(self):
        o = self.obs.astype(np.float32)
        o[:, :5] /= 1000.0      # degrees
        o[:, 5:] /= 1000000.0   # metres
        return o * SCALE

    def step(self, actions):
        acts = np.clip(np.rint(actions * 1000.0), -1000, 1000).astype(np.int64)
        self.p.stdin.write(" ".join(map(str, acts.reshape(-1))) + "\n"); self.p.stdin.flush()
        rows = self._rows(12)
        self.obs = rows[:, 4:]
        for i in np.flatnonzero(rows[:, 1] == 1):
            self.seeds[i] = self.following; self.following += 1
        return rows[:, 0] / 1e6, rows[:, 1].astype(bool), rows[:, 2], rows[:, 3] / 1e6

    def basket(self):
        """Whether each environment's episode now has its target over the basket (and so the wider box)."""
        if a.zone == "half":
            return self.seeds % 2 == 1
        return np.full(self.n, a.zone == "basket")

    def close(self):
        self.p.stdin.close(); assert self.p.wait() == 0


class Family:
    """Several `Env`, one a model, seen as one: observations and steps are concatenated in order."""

    def __init__(self, envs, seed, models):
        share = [envs // len(models) + (1 if i < envs % len(models) else 0) for i in range(len(models))]
        self.parts = [Env(n, seed + 10000 * i, m) for i, (n, m) in enumerate(zip(share, models))]

    def observed(self):
        return np.concatenate([e.observed() for e in self.parts])

    def basket(self):
        return np.concatenate([e.basket() for e in self.parts])

    def step(self, actions):
        out, at = [], 0
        for e in self.parts:
            out.append(e.step(actions[at:at + e.n])); at += e.n
        return tuple(np.concatenate([o[k] for o in out]) for k in range(4))

    def close(self):
        for e in self.parts:
            e.close()


REST = np.array([4.0, -101.0, 96.0, -95.0, 8.0], np.float32)                     # cancho-robot src/reach.cho
READY = np.array([19.0, -59.0, 29.0, 97.0, 8.0], np.float32)                     # reach.ready: a basket episode begins there
LEAST = np.array([-3, -102, 75, -95, -20], np.float32); MOST = np.array([18, -80, 97, -74, 40], np.float32)
# the basket's box (src/reach.cho least_in/most_in): rest, the basket's poses and the way between
LEAST_B = np.array([-3, -102, 0, -95, -20], np.float32); MOST_B = np.array([30, -54, 97, 100, 40], np.float32)


class Held:
    """An environment seen with five more numbers when `--held` (cancho-os docs/policy.md, D8): each joint's request
    held less its reading, in degrees, scaled by 0.01. The request is tracked here as `reach.step` keeps it, from what
    was sent and what the safety core answered: the rest pose at an episode's start, a refused request forgotten.
    `reach_env` is not changed; the board keeps the same request."""

    def __init__(self, e):
        self.e = e; self.n = e.n if hasattr(e, "n") else sum(p.n for p in e.parts)
        self.req = np.where(e.basket()[:, None], READY, REST)

    def observed(self):
        o = self.e.observed()
        if not a.held:
            return o
        return np.concatenate([o, (self.req - o[:, :5] / 0.01) * 0.01], 1).astype(np.float32)

    def step(self, actions):
        sent = np.clip(np.rint(actions * 1000.0), -1000, 1000) / 1000.0
        b = self.e.basket()[:, None]
        want = np.clip(self.req + sent * 4.0, np.where(b, LEAST_B, LEAST), np.where(b, MOST_B, MOST))
        r, over, rule, left = self.e.step(actions)
        self.req = np.where((rule == 0)[:, None], want, self.req)
        self.req[over] = np.where(self.e.basket()[over][:, None], READY, REST)
        return r, over, rule, left

    def close(self):
        self.e.close()


IN = 13 if a.held else 8


def mlp(out):
    return nn.Sequential(nn.Linear(IN, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, out))


pi, vf = mlp(5), mlp(1)
with torch.no_grad():
    pi[-1].weight.mul_(0.01); pi[-1].bias.zero_()
log_std = nn.Parameter(torch.full((5,), -0.5))
if a.init:
    start_from = torch.load(a.init)
    for net, key in ((pi, "pi"), (vf, "vf")):
        sd = dict(start_from[key])
        if sd["0.weight"].shape[1] < IN:
            # a policy of 8 inputs grown to 13: the new inputs' weights start at zero, so it acts as before
            w = torch.zeros(64, IN); w[:, :sd["0.weight"].shape[1]] = sd["0.weight"]; sd["0.weight"] = w
        net.load_state_dict(sd)
    log_std.data.copy_(start_from["log_std"])
params = list(pi.parameters()) + [log_std] + list(vf.parameters())
opt = torch.optim.Adam(params, lr=a.lr, eps=1e-5)
count = sum(p.numel() for p in params)


def dist(o):
    return torch.distributions.Normal(pi(o), log_std.exp())


def evaluate(seed, envs=200):
    """The first episode of each of `envs` environments, the policy's mean action: the line `reach` prints."""
    e = Held(Env(envs, seed))
    total = np.zeros(envs); final = np.zeros(envs); refused = np.zeros(envs, dtype=int)
    going = np.ones(envs, dtype=bool); cycles = 0
    while going.any():
        with torch.no_grad():
            act = pi(torch.from_numpy(e.observed())).numpy()
        r, over, rule, left = e.step(act)
        cycles += int(going.sum())
        total += np.where(going, r, 0.0)
        refused += np.where(going & (rule != 0), 1, 0)
        final = np.where(going & over, left, final)
        going &= ~over
    e.close()
    return ("policy ppo seed %d envs %d cycles %d return %d final %d near %d refused %d"
            % (seed, envs, cycles, round(total.mean() * 1000), round(final.mean() * 1e6), int((final < 0.01).sum()),
               int(refused.sum())))


if a.models:
    family = [l.strip() for l in open(a.models) if l.strip() and not l.startswith("#")]
    env = Held(Family(a.envs, 1000000 + 100000 * a.seed, family))
else:
    env = Held(Env(a.envs, 1000000 + 100000 * a.seed))
T, N = a.horizon, a.envs
log = open(os.path.join(a.out, "train.tsv"), "w")
log.write("update\tsteps\tmean_reward\tepisodes\tmean_final_mm\trefused\tstd\tseconds\n")
start = time.time(); steps = 0; t_env = 0.0
for u in range(1, a.updates + 1):
    obs = np.zeros((T, N, IN), np.float32); act = np.zeros((T, N, 5), np.float32); logp = np.zeros((T, N), np.float32)
    rew = np.zeros((T, N), np.float32); done = np.zeros((T, N), np.float32); val = np.zeros((T + 1, N), np.float32)
    finals = []; refusals = 0
    for t in range(T):
        o = env.observed(); obs[t] = o
        with torch.no_grad():
            ot = torch.from_numpy(o); d = dist(ot); x = d.sample()
            act[t] = x.numpy(); logp[t] = d.log_prob(x).sum(-1).numpy(); val[t] = vf(ot).squeeze(-1).numpy()
        t0 = time.time(); r, over, rule, left = env.step(act[t]); t_env += time.time() - t0
        rew[t] = r; done[t] = over; refusals += int((rule != 0).sum())
        finals += list(left[over])
    with torch.no_grad():
        val[T] = vf(torch.from_numpy(env.observed())).squeeze(-1).numpy()
    # generalised advantage estimation; an episode's end cuts the bootstrap
    adv = np.zeros((T, N), np.float32); g = np.zeros(N, np.float32)
    for t in reversed(range(T)):
        nonterm = 1.0 - done[t]
        delta = rew[t] + a.gamma * val[t + 1] * nonterm - val[t]
        g = delta + a.gamma * a.lam * nonterm * g; adv[t] = g
    ret = adv + val[:T]
    b_obs = torch.from_numpy(obs.reshape(-1, IN)); b_act = torch.from_numpy(act.reshape(-1, 5))
    b_logp = torch.from_numpy(logp.reshape(-1)); b_adv = torch.from_numpy(adv.reshape(-1)); b_ret = torch.from_numpy(ret.reshape(-1))
    for _ in range(a.epochs):
        perm = torch.randperm(T * N)
        for i in range(0, T * N, a.minibatch):
            idx = perm[i:i + a.minibatch]
            d = dist(b_obs[idx]); lp = d.log_prob(b_act[idx]).sum(-1)
            ad = b_adv[idx]; ad = (ad - ad.mean()) / (ad.std() + 1e-8)
            ratio = (lp - b_logp[idx]).exp()
            loss_pi = -torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad).mean()
            loss_v = 0.5 * (vf(b_obs[idx]).squeeze(-1) - b_ret[idx]).pow(2).mean()
            loss = loss_pi + loss_v - a.entropy * d.entropy().sum(-1).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 0.5); opt.step()
    steps += T * N
    line = "%d\t%d\t%.5f\t%d\t%.1f\t%d\t%.3f\t%.1f" % (
        u, steps, rew.mean(), len(finals), (np.mean(finals) * 1000 if finals else float("nan")), refusals,
        float(log_std.detach().exp().mean()), time.time() - start)
    log.write(line + "\n"); log.flush()
    if u % 10 == 0 or u == 1:
        print(line, flush=True)
env.close()
wall = time.time() - start
torch.save({"pi": pi.state_dict(), "log_std": log_std.data, "vf": vf.state_dict()}, os.path.join(a.out, "policy.pt"))
with open(os.path.join(a.out, "eval.txt"), "w") as f:
    for s in (1, 1001, 2001):
        line = evaluate(s); print(line, flush=True); f.write(line + "\n")
    tail = "parameters %d steps %d seconds %.1f of which the environment %.1f" % (count, steps, wall, t_env)
    print(tail); f.write(tail + "\n")
