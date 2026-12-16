"""C2, step 2 (docs/design.md section 54): the reach trainer in cancho (`reach_ppo`) gone over by a second
implementation. A comparison helper: numpy, and torch for one check when it is installed.

  python3 scripts/c2_loop.py build/ppo build/reach_ppo <cancho-robot's reach_env>

What is written a second time here: the generator (MRG32k3a, the normal, the shuffle), the starting parameters, the
growth from 8 to 13 inputs, the networks, the observation with the request held, the evaluation; and, from the
experience `reach_ppo train --dump` leaves, one whole update: every observation, reward and end replayed through
`reach_env`'s pipe with the actions the trainer took, each action's normal found again in the generator's stream,
its log-probability, the values, the advantages, and (with torch, in float64) the parameters after the epochs."""
import math, os, struct, subprocess, sys, tempfile
import numpy as np

PPO, TRAIN, ENV = sys.argv[1:4]
bad = 0
d = tempfile.mkdtemp(prefix="c2l_")


def say(ok, text):
    global bad
    print(("ok   " if ok else "FAIL ") + text)
    bad += 0 if ok else 1


def run(*args):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True)


def f64(path):
    return np.fromfile(path, "<f8")


def put(name, x):
    p = os.path.join(d, name); np.asarray(x, dtype="<f8").reshape(-1).tofile(p); return p


# ---- the generator, a second time
M1, M2 = 4294967087, 4294944443


class Gen:
    def __init__(self, seed=None, state=None):
        if state is not None:
            self.s = list(state); return
        z = seed % 2147483647 + 1; self.s = []
        for _ in range(6):
            z = (z * 69069 + 12345) % 4294944443; self.s.append(z % 4294944442 + 1)
        for _ in range(20):
            self.unit()

    def unit(self):
        s = self.s
        p1 = (1403580 * s[1] - 810728 * s[0]) % M1; s[0], s[1], s[2] = s[1], s[2], p1
        p2 = (527612 * s[5] - 1370589 * s[3]) % M2; s[3], s[4], s[5] = s[4], s[5], p2
        return ((p1 - p2) if p1 > p2 else (p1 - p2 + M1)) * 2.328306549295727688e-10

    def normal(self):
        u = self.unit(); v = self.unit()
        return math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * v)

    def shuffle(self, n):
        o = list(range(n))
        for i in range(n - 1, 0, -1):
            j = min(int(self.unit() * (i + 1)), i); o[i], o[j] = o[j], o[i]
        return o


g = Gen(state=[12345] * 6)
say(abs(g.unit() - 0.1270111220) < 1e-10 and abs(g.unit() - 0.3185275654) < 1e-10, "this file's MRG32k3a gives the generator's published first numbers from 12345")
N = 100000
done = run(PPO, "draw", 7, N, os.path.join(d, "draw"))
got = f64(os.path.join(d, "draw")) if done.returncode == 0 else np.zeros(3 * N)
g = Gen(7); units = np.array([g.unit() for _ in range(N)]); normals = np.array([g.normal() for _ in range(N)]); order = g.shuffle(N)
say(np.array_equal(got[:N], units) and got[:N].min() > 0 and got[:N].max() < 1, "%d numbers of 0 to 1 from seed 7 are this file's, bit for bit" % N)
say(np.max(np.abs(got[N:2 * N] - normals)) < 1e-12, "%d normals are this file's" % N)
say(np.array_equal(got[2 * N:], np.array(order, float)) and sorted(got[2 * N:].astype(int)) == list(range(N)), "the order drawn is this file's, and every place once")
z = got[N:2 * N]
say(abs(z.mean()) < 0.012 and abs(z.var() - 1) < 0.015 and abs((z ** 4).mean() - 3) < 0.1 and abs(np.corrcoef(z[:-1], z[1:])[0, 1]) < 0.012 and abs(got[:N].mean() - 0.5) < 0.004,
    "the normals' mean, variance, fourth moment and a number's correlation with the next are a normal's (%.4f, %.4f, %.3f)" % (z.mean(), z.var(), (z ** 4).mean()))
other = run(PPO, "draw", 8, 1000, os.path.join(d, "draw8"))
say(not np.array_equal(f64(os.path.join(d, "draw8"))[:1000], got[:1000]), "another seed gives other numbers")

# ---- the parameters' layout, the start and the growth
H = 64


def net(n_in, n_out):
    return H * n_in + H + H * H + H + n_out * H + n_out


def count(n_in):
    return net(n_in, 5) + 5 + net(n_in, 1)


def layers(P, at, n_in, n_out):
    out = []
    for fi, fo in ((n_in, H), (H, H), (H, n_out)):
        W = P[at:at + fo * fi].reshape(fo, fi); at += fo * fi
        b = P[at:at + fo]; at += fo
        out.append((W, b))
    return out


def forward(P, at, n_in, n_out, x):
    (w1, b1), (w2, b2), (w3, b3) = layers(P, at, n_in, n_out)
    return np.tanh(np.tanh(x @ w1.T + b1) @ w2.T + b2) @ w3.T + b3


def start(n_in, seed):
    g = Gen(seed); P = np.zeros(count(n_in)); at = 0
    for n_out in (5, 1):
        for fi, many in ((n_in, H * n_in + H), (H, H * H + H), (H, n_out * H + n_out)):
            for _ in range(many):
                P[at] = (2.0 * g.unit() - 1.0) / math.sqrt(fi); at += 1
        if n_out == 5:
            P[at - 5 * H - 5:at - 5] *= 0.01; P[at - 5:at] = 0.0
            P[at:at + 5] = -0.5; at += 5
    return P


def grown(P, a, b):
    out = []; at = 0
    for n_out, tail in ((5, 5), (1, 0)):
        W = P[at:at + H * a].reshape(H, a); at += H * a
        out.append(np.concatenate([W, np.zeros((H, b - a))], 1).reshape(-1))
        rest = H + H * H + H + n_out * H + n_out + tail
        out.append(P[at:at + rest]); at += rest
    return np.concatenate(out)


for n_in in (8, 13):
    done = run(PPO, "start", n_in, 3, os.path.join(d, "start"))
    P = f64(os.path.join(d, "start")); want = start(n_in, 3)
    (w1, b1), (w2, b2), (w3, b3) = layers(P, 0, n_in, 5) if len(P) == count(n_in) else [(np.ones(1), np.ones(1))] * 3
    lim = 1 / math.sqrt(n_in)
    ok = (len(P) == count(n_in) and np.max(np.abs(P - want)) < 1e-15 and 0.97 * lim < np.abs(w1).max() <= lim and 0.97 / 8 < np.abs(w2).max() <= 1 / 8
          and 0.9 * 0.01 / 8 < np.abs(w3).max() <= 0.01 / 8 and not b3.any() and np.all(P[net(n_in, 5):net(n_in, 5) + 5] == -0.5)
          and abs(P[net(n_in, 5) + 5:].mean()) < 0.01 and 0.97 / 8 < np.abs(layers(P, net(n_in, 5) + 5, n_in, 1)[2][0]).max() <= 1 / 8)
    say(ok, "a training of %d inputs begins as torch begins one: each layer uniform to 1/sqrt(its inputs), the policy's last a hundredth and no bias, log std -0.5" % n_in)
P8 = start(8, 9) + 0.0; P8[net(8, 5) - 5:net(8, 5)] = 0.3
done = run(PPO, "grown", 8, 13, put("p8", P8), os.path.join(d, "p13"))
got = f64(os.path.join(d, "p13")) if done.returncode == 0 else np.zeros(1)
x = np.random.default_rng(1).normal(size=(50, 13))
say(got.shape == (count(13),) and np.array_equal(got, grown(P8, 8, 13)) and np.allclose(forward(got, 0, 13, 5, x), forward(P8, 0, 8, 5, x[:, :8]), atol=1e-15)
    and np.allclose(forward(got, net(13, 5) + 5, 13, 1, x), forward(P8, net(8, 5) + 5, 8, 1, x[:, :8]), atol=1e-15),
    "parameters of 8 inputs grown to 13 are this file's, and both networks answer as before whatever the five new inputs are")

# ---- the environment behind its pipe, and the request held, a second time
REST = np.array([4.0, -101.0, 96.0, -95.0, 8.0]); LEAST = np.array([-3.0, -102, 75, -95, -20]); MOST = np.array([18.0, -80, 97, -74, 40])
# an episode with its target over the basket (cancho-robot src/reach.cho: ready, least_in, most_in) begins at the ready
# pose and keeps its request in a wider box; with `--half` those are the episodes of an odd seed
READY = np.array([19.0, -59.0, 29.0, 97.0, 8.0]); LEAST_B = np.array([-3.0, -102, 0, -95, -20]); MOST_B = np.array([30.0, -54, 97, 100, 40])


def away(x):
    """Rounded to a whole number, a half away from zero."""
    return np.where(x < 0, -np.floor(0.5 - x), np.floor(x + 0.5))


class Env:
    def __init__(self, envs, seed, model="", zone=()):
        self.n = envs
        self.p = subprocess.Popen([ENV] + list(zone) + [str(envs), str(seed)] + model.split(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert self.p.stdout.readline().split()[:2] == ["envs", str(envs)]
        # each environment's seed, as reach_env gives them: seed + i first, then the next not yet used as one ends
        self.zone = tuple(zone); self.seeds = seed + np.arange(envs); self.following = seed + envs
        self.obs = self.rows(8); self.req = np.where(self.basket()[:, None], READY, REST)

    def basket(self):
        """Whether each environment's episode now has its target over the basket."""
        return self.seeds % 2 == 1 if self.zone == ("--half",) else np.full(self.n, self.zone == ("--basket",))

    def rows(self, k):
        r = np.array([self.p.stdout.readline().split() for _ in range(self.n)], dtype=np.int64); assert r.shape == (self.n, k); return r

    def observed(self, n_in):
        deg = self.obs[:, :5] / 1000.0
        o = np.concatenate([deg * 0.01, self.obs[:, 5:] / 1e6 * 10.0], 1)
        return o if n_in == 8 else np.concatenate([o, (self.req - deg) * 0.01], 1)

    def step(self, actions):
        sent = np.clip(away(actions * 1000.0), -1000, 1000)
        self.p.stdin.write(" ".join(str(int(v)) for v in sent.reshape(-1)) + "\n"); self.p.stdin.flush()
        r = self.rows(12); self.obs = r[:, 4:]
        b = self.basket()[:, None]
        want = np.clip(self.req + sent / 1000.0 * 4.0, np.where(b, LEAST_B, LEAST), np.where(b, MOST_B, MOST))
        self.req = np.where((r[:, 2] == 0)[:, None], want, self.req)
        for i in np.flatnonzero(r[:, 1] == 1):
            self.seeds[i] = self.following; self.following += 1
        over = r[:, 1] == 1; self.req[over] = np.where(self.basket()[over][:, None], READY, REST)
        return r[:, 0] / 1e6, r[:, 1] == 1, r[:, 2] != 0, r[:, 3] / 1e6

    def close(self):
        self.p.stdin.close(); self.p.wait()


def evaluate(P, n_in, seed, model="", zone=(), envs=200):
    e = Env(envs, seed, model, zone)
    total = np.zeros(envs); final = np.zeros(envs); refused = 0; going = np.ones(envs, bool); cycles = 0
    while going.any():
        r, over, rule, left = e.step(forward(P, 0, n_in, 5, e.observed(n_in)))
        cycles += int(going.sum()); total += np.where(going, r, 0.0); refused += int((going & rule).sum())
        final = np.where(going & over, left, final); going &= ~over
    e.close()
    return "policy ppo seed %d envs %d cycles %d return %d final %d near %d refused %d\n" % (
        seed, envs, cycles, int(away(total.mean() * 1000)), int(away(final.mean() * 1e6)), int((final < 0.01).sum()), refused)


def evaluations(P, n_in, model="", zone=()):
    return "".join(evaluate(P, n_in, s, model, zone) for s in (1, 1001, 2001))


# ---- a first training, small, from nothing: 8 inputs
SOURCE = "3 4 12 3 0 3 3 16 6 -6 2 2 16 10 12 3 4 12 3 0 3 3 20 10 0"          # cancho-robot src/sim.cho, left_model
OTHER = "2 4 12 3 0 3 4 16 6 -3 2 2 20 10 12 4 4 12 6 0 3 3 20 7 3"
THIRD = "3 3 16 3 3 3 3 12 6 -6 3 2 16 10 9 3 4 12 3 0 2 3 20 10 0"
d0 = os.path.join(d, "d0"); os.mkdir(d0)
done = run(TRAIN, "train", d0, "--seed", 3, "--updates", 2, "--envs", 16, "--horizon", 60, "--minibatch", 256)
P0 = f64(os.path.join(d0, "policy.f64")) if done.returncode == 0 else np.zeros(count(8))
want = evaluations(P0, 8)
say(done.returncode == 0 and open(os.path.join(d0, "eval.txt")).read() == want and done.stdout.endswith(want),
    "a policy of 8 inputs trained here is scored as this file scores it over reach_env's pipe, three lines byte for byte" + ("" if done.returncode == 0 else ": " + done.stderr[:200]))
say(run(TRAIN, "eval", os.path.join(d0, "policy.f64")).stdout == want, "`reach_ppo eval` prints the same three lines")
lines = evaluations(P0, 8, OTHER, ("--basket",))
got = run(TRAIN, "eval", os.path.join(d0, "policy.f64"), "--model", OTHER, "--basket").stdout
say(got == lines and lines != want, "and on another model with the targets in the basket, as `reach_env --basket` gives them")
head = open(os.path.join(d0, "weights.txt")).read().split("\n")
bits = [struct.unpack("<q", struct.pack("<d", v))[0] for v in P0[:net(8, 5)]]
say(head[0] == "policy 8 64 64 5 tanh" and [int(v) for v in head[1:-1]] == bits and head[-1] == "", "weights.txt is the policy's %d weights as a float64's bits, under the line the board reads" % len(bits))
done = run(TRAIN, "weights", os.path.join(d0, "policy.f64"), os.path.join(d, "w.txt"))
say(done.returncode == 0 and open(os.path.join(d, "w.txt")).read() == open(os.path.join(d0, "weights.txt")).read() and run(TRAIN, "weights", os.path.join(d0, "weights.txt"), os.path.join(d, "w2.txt")).returncode == 2
    and not os.path.exists(os.path.join(d, "w2.txt")), "`reach_ppo weights` writes that file from the parameters, and refuses a file that is not parameters")

# ---- one update gone over: 13 inputs, a family of three models, from the policy above
fam = os.path.join(d, "family.txt"); open(fam, "w").write("# three models\n%s\n%s\n%s\n" % (SOURCE, OTHER, THIRD))
d1 = os.path.join(d, "d1"); os.mkdir(d1)
E, T, EPOCHS, MB, SEED = 11, 130, 2, 500, 4
args = ["train", d1, "--seed", SEED, "--updates", 1, "--envs", E, "--horizon", T, "--epochs", EPOCHS, "--minibatch", MB, "--held", "--models", fam,
        "--model", OTHER, "--init", os.path.join(d0, "policy.f64"), "--dump"]
done = run(TRAIN, *args)
if done.returncode != 0:
    say(False, "the training to go over failed: " + done.stderr[:300]); sys.exit(1)
d1t = tempfile.mkdtemp(prefix="c2lt_")
done = run(TRAIN, *(args[:1] + [d1t] + args[2:] + ["--threads", 3]))
say(done.returncode == 0 and all(open(os.path.join(d1, f), "rb").read() == open(os.path.join(d1t, f), "rb").read() for f in ("policy.f64", "weights.txt", "eval.txt", "rows.f64", "traj.f64")),
    "that training with `--threads 3` writes the same parameters, weights, evaluation and experience, byte for byte")
P = grown(P0, 8, 13); W = 13 + 8; ALL = T * E
rows = f64(os.path.join(d1, "rows.f64")).reshape(ALL, W); traj = f64(os.path.join(d1, "traj.f64"))
rew = traj[:ALL].reshape(T, E); over = traj[ALL:2 * ALL].reshape(T, E); val = traj[2 * ALL:].reshape(T + 1, E)
share = [E // 3 + (1 if i < E % 3 else 0) for i in range(3)]
parts = [Env(n, 1000000 + 100000 * SEED + 10000 * i, m) for i, (n, m) in enumerate(zip(share, (SOURCE, OTHER, THIRD)))]
g = Gen(SEED); ls = P[net(13, 5):net(13, 5) + 5]
worst = dict(obs=0.0, rew=0.0, z=0.0, lp=0.0, val=0.0); ends = 0; finals = []; refused = 0; wrong_over = 0
for t in range(T + 1):
    obs = np.concatenate([e.observed(13) for e in parts])
    v = forward(P, net(13, 5) + 5, 13, 1, obs)[:, 0]
    worst["val"] = max(worst["val"], np.max(np.abs(v - val[t])))
    if t == T:
        break
    r = rows[t * E:(t + 1) * E]
    worst["obs"] = max(worst["obs"], np.max(np.abs(obs - r[:, :13])))
    mean = forward(P, 0, 13, 5, obs); zs = (r[:, 13:18] - mean) / np.exp(ls)
    drawn = np.array([[g.normal() for _ in range(5)] for _ in range(E)])
    worst["z"] = max(worst["z"], np.max(np.abs(zs - drawn)))
    lp = (-0.5 * drawn ** 2 - ls - 0.5 * math.log(2 * math.pi)).sum(1)
    worst["lp"] = max(worst["lp"], np.max(np.abs(lp - r[:, 18])))
    at = 0; out = []
    for e in parts:
        out.append(e.step(r[at:at + e.n, 13:18])); at += e.n
    rr, oo, ru, left = (np.concatenate([o[k] for o in out]) for k in range(4))
    worst["rew"] = max(worst["rew"], np.max(np.abs(rr - rew[t]))); wrong_over += int((oo != (over[t] == 1)).sum())
    ends += int(oo.sum()); finals += list(left[oo]); refused += int(ru.sum())
for e in parts:
    e.close()
say(worst["obs"] < 1e-12 and worst["rew"] < 1e-12 and wrong_over == 0 and ends >= E,
    "%d cycles of %d environments on three models, %d episodes ended and begun again: every observation (the request held in it), reward and end is what reach_env gives for the actions taken" % (T, E, ends))
say(worst["z"] < 1e-9, "every action is the policy's mean and its spread times the next normal of the generator's stream from the seed (worst %.1e)" % worst["z"])
say(worst["lp"] < 1e-9 and worst["val"] < 1e-11, "each action's log-probability and each value, the one after the last cycle too, are this file's networks'")
adv = np.zeros((T, E)); run_ = np.zeros(E)
for t in reversed(range(T)):
    on = 1.0 - over[t]
    run_ = rew[t] + 0.99 * val[t + 1] * on - val[t] + 0.99 * 0.95 * on * run_; adv[t] = run_
say(np.max(np.abs(rows[:, 19] - adv.reshape(-1))) < 1e-12 and np.max(np.abs(rows[:, 20] - (adv + val[:T]).reshape(-1))) < 1e-12, "the advantages and returns in the rows are this file's from those rewards, ends and values")
line = open(os.path.join(d1, "train.tsv")).read().split("\n")
want = "1\t%d\t%.5f\t%d\t%.1f\t%d\t" % (ALL, away(rew.mean() * 1e5) / 1e5, ends, away(np.mean(finals) * 1e4) / 10, refused)
say(len(line) == 3 and line[0].startswith("update\tsteps\tmean_reward") and line[1].startswith(want), "train.tsv's line says that update: " + line[1][:len(want) + 6].replace("\t", " "))

Pn = f64(os.path.join(d1, "policy.f64"))
try:
    import torch
except ImportError:
    torch = None
if torch is None:
    print("skip the parameters after the epochs: torch is not installed")
else:
    torch.set_default_dtype(torch.float64)
    tp = [torch.nn.Parameter(torch.tensor(a.copy())) for a in sum(([w, b] for w, b in layers(P, 0, 13, 5)), [])]
    tl = torch.nn.Parameter(torch.tensor(ls.copy()))
    tv = [torch.nn.Parameter(torch.tensor(a.copy())) for a in sum(([w, b] for w, b in layers(P, net(13, 5) + 5, 13, 1)), [])]
    params = tp + [tl] + tv

    def tnet(q, x):
        return torch.tanh(torch.tanh(x @ q[0].T + q[1]) @ q[2].T + q[3]) @ q[4].T + q[5]

    opt = torch.optim.Adam(params, lr=3e-4, eps=1e-5); R = torch.tensor(rows); steps = 0
    for _ in range(EPOCHS):
        order = g.shuffle(ALL)
        for i in range(0, ALL, MB):
            b = R[order[i:i + MB]]
            dist = torch.distributions.Normal(tnet(tp, b[:, :13]), tl.exp()); lp = dist.log_prob(b[:, 13:18]).sum(-1)
            ad = b[:, 19]; ad = (ad - ad.mean()) / (ad.std() + 1e-8); ratio = (lp - b[:, 18]).exp()
            loss = -torch.min(ratio * ad, ratio.clamp(0.8, 1.2) * ad).mean() + 0.5 * (tnet(tv, b[:, :13]).squeeze(-1) - b[:, 20]).pow(2).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 0.5); opt.step(); steps += 1
    want = torch.cat([q.detach().reshape(-1) for q in params]).numpy()
    moved = float(np.max(np.abs(want - P)))
    say(Pn.shape == want.shape and np.max(np.abs(Pn - want)) < 1e-9 * moved and moved > 1e-4,
        "the parameters after %d epochs (%d steps of Adam, minibatches of %d in the generator's order, the last one short) are torch's in float64 to 1e-9 of how far they moved (%.2g)" % (EPOCHS, steps, MB, moved))
want = evaluations(Pn, 13, OTHER)
say(open(os.path.join(d1, "eval.txt")).read() == want, "the policy of 13 inputs is scored on `--model`'s model as this file scores it, byte for byte")
for zone in ("--basket", "--half"):
    lines = evaluations(Pn, 13, OTHER, (zone,))
    got = run(TRAIN, "eval", os.path.join(d1, "policy.f64"), "--model", OTHER, zone).stdout
    say(got == lines and lines != want, "and with `%s`, where a basket episode's request begins at the ready pose and stays in the basket's box" % zone)
# one update with `--half --held`, gone over: the request held of each episode, as its zone has it
dh = os.path.join(d, "dh"); os.mkdir(dh)
EH, TH = 6, 260
done = run(TRAIN, "train", dh, "--seed", 5, "--updates", 1, "--envs", EH, "--horizon", TH, "--epochs", 1, "--minibatch", 500, "--held", "--half", "--model", OTHER,
           "--init", os.path.join(d1, "policy.f64"), "--dump")
if done.returncode != 0:
    say(False, "the training with --half to go over failed: " + done.stderr[:300]); sys.exit(1)
rows = f64(os.path.join(dh, "rows.f64")).reshape(TH * EH, 13 + 8); traj = f64(os.path.join(dh, "traj.f64"))
rew = traj[:TH * EH].reshape(TH, EH); over = traj[TH * EH:2 * TH * EH].reshape(TH, EH)
e = Env(EH, 1000000 + 100000 * 5, OTHER, ("--half",)); bad = 0.0; wrong = 0; ends = 0; both = set()
for t in range(TH):
    r = rows[t * EH:(t + 1) * EH]; both |= set(e.basket().tolist())
    bad = max(bad, np.max(np.abs(e.observed(13) - r[:, :13])))
    rr, oo, ru, left = e.step(r[:, 13:18])
    bad = max(bad, np.max(np.abs(rr - rew[t]))); wrong += int((oo != (over[t] == 1)).sum()); ends += int(oo.sum())
e.close()
say(bad < 1e-12 and wrong == 0 and ends >= EH and both == {True, False},
    "%d cycles of %d environments with `--half`, %d episodes ended and begun again, some over the basket and some not: every observation (the request held in it), reward and end is reach_env's" % (TH, EH, ends))
done = run(TRAIN, "weights", os.path.join(d1, "policy.f64"), os.path.join(d, "w13.txt"))
w13 = open(os.path.join(d, "w13.txt")).read() if done.returncode == 0 else ""
say(w13 == open(os.path.join(d1, "weights.txt")).read() and w13.startswith("policy 13 64 64 5 tanh\n") and w13.count("\n") == 1 + net(13, 5), "and the policy of 13 inputs' %d weights" % net(13, 5))
again = os.path.join(d, "d2"); os.mkdir(again); args[1] = again; run(TRAIN, *args)
other = os.path.join(d, "d3"); os.mkdir(other); args[1] = other; args[3] = 5; run(TRAIN, *args)
say(np.array_equal(f64(os.path.join(again, "policy.f64")), Pn) and not np.array_equal(f64(os.path.join(other, "policy.f64")), Pn), "the same command gives the same parameters, bit for bit, and another seed others")

# ---- what is refused
none = os.path.join(d, "none"); os.mkdir(none); p13 = os.path.join(d1, "policy.f64")
cases = {"no command": [], "no seed": ["train", none], "an option that is not one": ["train", none, "--seed", 1, "--fast"], "a seed that is a word": ["train", none, "--seed", "one"],
         "a model of 24 numbers": ["train", none, "--seed", 1, "--model", SOURCE[:-2]], "a model with no delay": ["train", none, "--seed", 1, "--model", "0" + SOURCE[1:]],
         "a family that is not there": ["train", none, "--seed", 1, "--models", os.path.join(d, "no.txt")], "more models than environments": ["train", none, "--seed", 1, "--envs", 2, "--models", fam],
         "a minibatch of one row": ["train", none, "--seed", 1, "--minibatch", 1], "parameters of 13 inputs without --held": ["train", none, "--seed", 1, "--init", p13],
         "parameters cut short": ["train", none, "--seed", 1, "--init", put("cut", Pn[:-1])], "eval of a file that is not parameters": ["eval", fam]}
wrong = [k for k, v in cases.items() if run(TRAIN, *v).returncode != 2]
say(not wrong and not os.listdir(none), "twelve commands that are not a training or an evaluation are refused with status 2 and nothing written" + (": " + ", ".join(wrong) if wrong else ""))
sys.exit(1 if bad else 0)
