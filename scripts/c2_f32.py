"""C2 in binary32 (docs/design.md section 57): `ppo`'s update with the binary32 setting (lib/rl/ppo32.cho) against
torch's in float32. A comparison helper: torch and numpy are the second implementations and nothing of the package
needs them.

  python3 scripts/c2_f32.py build/ppo [build/reach_ppo]

With `reach_ppo`, one small update of `reach_ppo train --f32 --dump` is gone over from what it leaves.

The torch side is scripts/c1_reach_ppo.py's update on float32 tensors, as that script runs it. torch adds a matrix
product in an order of its own, so the loss and the gradients are held to a bound and not to the bit. What has one
order is held to the bit: Adam's step from a gradient (numpy, an element at a time) and the advantages (the script's
own loop). Every number the tool writes must be a binary32, and the binary64 update's must not be."""
import os, subprocess, sys, tempfile
import numpy as np
import torch
import torch.nn as nn

PPO = sys.argv[1]
torch.set_default_dtype(torch.float32)
F = np.float32
bad = 0
d = tempfile.mkdtemp(prefix="c2f_")


def say(ok, text):
    global bad
    print(("ok   " if ok else "FAIL ") + text)
    bad += 0 if ok else 1


def put(name, x):
    p = os.path.join(d, name); np.asarray(x, dtype="<f8").reshape(-1).tofile(p); return p


def run(*args):
    return subprocess.run([PPO] + list(args), capture_output=True, text=True)


def single(x):
    return bool(np.all(x.astype(F).astype(np.float64) == x))


def nets(n_in, seed):
    torch.manual_seed(seed)
    def mlp(out):
        return nn.Sequential(nn.Linear(n_in, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, out))
    pi, vf = mlp(5), mlp(1)
    log_std = nn.Parameter(torch.full((5,), -0.5) + 0.1 * torch.randn(5))
    return pi, vf, log_std, list(pi.parameters()) + [log_std] + list(vf.parameters())


def flat(ts):
    return torch.cat([t.detach().reshape(-1) for t in ts]).numpy().astype(np.float64)


def batch(n_in, rows, pi, log_std, seed):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(rows, n_in, generator=g)
    with torch.no_grad():
        mean = pi(obs)
        act = mean + (log_std.exp() * 1.3) * torch.randn(rows, 5, generator=g)
        logp = torch.distributions.Normal(mean + 0.05 * torch.randn(rows, 5, generator=g), (log_std + 0.05).exp()).log_prob(act).sum(-1)
    adv = torch.randn(rows, generator=g) * 2.0 + 0.3
    ret = torch.randn(rows, generator=g)
    return obs, act, logp, adv, ret


def rows_of(b):
    return torch.cat([b[0], b[1], b[2][:, None], b[3][:, None], b[4][:, None]], 1).numpy()


def loss_of(pi, vf, log_std, b, clip, ent):
    obs, act, logp, adv, ret = b
    dist = torch.distributions.Normal(pi(obs), log_std.exp())
    lp = dist.log_prob(act).sum(-1)
    ad = (adv - adv.mean()) / (adv.std() + 1e-8)
    ratio = (lp - logp).exp()
    loss_pi = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad).mean()
    loss_v = 0.5 * (vf(obs).squeeze(-1) - ret).pow(2).mean()
    entropy = dist.entropy().sum(-1).mean()
    return loss_pi, loss_v, entropy, loss_pi + loss_v - ent * entropy


def rel(a, b):
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


LOSS, GRAD = float(os.environ.get("C2F_LOSS", "1e-6")), float(os.environ.get("C2F_GRAD", "1e-5"))
for n_in, rows, clip, ent, seed in ((8, 512, 0.2, 0.0, 1), (13, 512, 0.2, 0.01, 2), (13, 4096, 0.1, 0.0, 3), (8, 2, 0.2, 0.0, 4), (1, 64, 0.3, 0.5, 5)):
    pi, vf, log_std, params = nets(n_in, seed)
    b = batch(n_in, rows, pi, log_std, seed + 100)
    lpi, lv, e, whole = loss_of(pi, vf, log_std, b, clip, ent)
    for p in params:
        p.grad = None
    whole.backward()
    want = np.concatenate([[lpi.item(), lv.item(), e.item(), whole.item()], flat([p.grad for p in params])])
    name = "%d inputs, %d rows, clip %.1f, entropy %.2f" % (n_in, rows, clip, ent)
    pp = put("p", flat(params)); bp = put("b", rows_of(b)); out = os.path.join(d, "o")
    done = run("loss", put("s", [n_in, clip, ent, 3e-4, 1e-5, 0.5, 1, 1, 0]), pp, bp, out)
    if done.returncode != 0:
        say(False, name + ": the tool failed: " + done.stderr.strip()[:200]); continue
    got = np.fromfile(out, "<f8")
    a, g = rel(got[:4], want[:4]), rel(got[4:], want[4:])
    say(got.shape == want.shape and a < LOSS and g < GRAD, "the loss's four numbers are torch's float32 ones to %.0e and every gradient to %.0e of the largest: %s: worst %.1e and %.1e" % (LOSS, GRAD, name, a, g))
    run("loss", put("s", [n_in, clip, ent, 3e-4, 1e-5, 0.5, 1, 0, 0]), pp, bp, out)
    wide = np.fromfile(out, "<f8")
    say(single(got) and not single(wide) and rel(wide, got) < 1e-3 and not np.array_equal(wide, got), "  every number written is a binary32, and without the setting it is the binary64 update, which writes others")

for n_in, rows, steps, lr, most, seed in ((8, 256, 25, 3e-4, 0.5, 11), (13, 256, 25, 1e-3, 0.5, 12), (8, 128, 10, 3e-4, 1e6, 13)):
    pi, vf, log_std, params = nets(n_in, seed)
    b = batch(n_in, rows, pi, log_std, seed + 100)
    pp = put("p", flat(params)); bp = put("b", rows_of(b)); out = os.path.join(d, "o")
    start = flat(params).copy(); n = len(start)
    # one step, the gradient the tool's own: Adam as torch writes it, numpy float32, an element at a time
    run("loss", put("s", [n_in, 0.2, 0.0, lr, 1e-5, most, 1, 1, 0]), pp, bp, out)
    g = np.fromfile(out, "<f8")[4:].astype(F)
    size = F(np.sqrt(np.sum(g.astype(np.float64) ** 2)))
    coef = min(F(1.0), F(most) / (size + F(1e-6))) if most > 0 else F(1.0)
    g = g * coef
    m = F(0.0) + F(1 - 0.9) * (g - F(0.0)); v = F(0.0) * F(0.999) + F(1 - 0.999) * g * g
    one = start.astype(F) + F(-lr / (1 - 0.9)) * m / (np.sqrt(v) / F(np.sqrt(1 - 0.999)) + F(1e-5))
    run("steps", put("s", [n_in, 0.2, 0.0, lr, 1e-5, most, 1, 1, 0]), pp, bp, out)
    got = np.fromfile(out, "<f8")
    say(got.size == n + 1 and np.array_equal(got[:n].astype(F), one) and single(got) and got[n] == float(size) and float(np.max(np.abs(one - start))) > 1e-5,
        "one step of Adam from the tool's gradient (lr %g, norm %.3g for at most %g), %d inputs: numpy's float32, bit for bit" % (lr, float(size), most, n_in))
    opt = torch.optim.Adam(params, lr=lr, eps=1e-5)
    norms = []
    for _ in range(steps):
        whole = loss_of(pi, vf, log_std, b, 0.2, 0.0)[3]
        opt.zero_grad(); whole.backward(); norms.append(float(nn.utils.clip_grad_norm_(params, most))); opt.step()
    want = np.concatenate([flat(params), norms])
    done = run("steps", put("s", [n_in, 0.2, 0.0, lr, 1e-5, most, steps, 1, 0]), pp, bp, out)
    got = np.fromfile(out, "<f8") if done.returncode == 0 else np.zeros(1)
    moved = float(np.max(np.abs(want[:n] - start)))
    BOUND = float(os.environ.get("C2F_STEPS", "1e-3"))
    worst = float(np.max(np.abs(got[:n] - want[:n]))) / moved if got.shape == want.shape else 1.0
    say(got.shape == want.shape and worst < BOUND and rel(got[n:], want[n:]) < 1e-4 and moved > 1e-3 and single(got),
        "%d updates in a row (lr %g), %d inputs: the parameters after are torch's float32 ones to %.0e of how far they moved (%.2g): worst %.1e; each norm to 1e-4" % (steps, lr, n_in, BOUND, moved, worst))

# the loss and its gradient a third time: numpy float32, every sum in lib/rl/ppo32.cho's order, bit for bit. This is
# what tells a binary32 sum from a binary64 one rounded at the end, which the bounds above cannot.
import math


def e32(x):
    return F(math.exp(float(x)))


def l32(x):
    return F(math.log(float(x)))


def t32(v):
    return np.array([math.tanh(float(x)) for x in v], F)


def shapes(n_in, n_out):
    return [(64, n_in), (64,), (64, 64), (64,), (n_out, 64), (n_out,)]


def cut(P, at, n_in, n_out):
    out = []
    for sh in shapes(n_in, n_out):
        k = int(np.prod(sh)); out.append(P[at:at + k].reshape(sh)); at += k
    return out, at


def lay(W, bias, x, bent):
    s_ = np.zeros(W.shape[0], F)
    for c in range(W.shape[1]):
        s_ = s_ + W[:, c] * x[c]
    s_ = s_ + bias
    return t32(s_) if bent else s_


def fwd(L, x):
    h1 = lay(L[0], L[1], x, True); h2 = lay(L[2], L[3], h1, True)
    return h1, h2, lay(L[4], L[5], h2, False)


def back(L, G, x, h1, h2, dy):
    d2 = np.zeros(64, F); d1 = np.zeros(64, F)
    for r in range(len(dy)):
        G[4][r] += dy[r] * h2; d2 = d2 + L[4][r] * dy[r]; G[5][r] += dy[r]
    d2 = d2 * (F(1) - h2 * h2)
    for r in range(64):
        G[2][r] += d2[r] * h1; d1 = d1 + L[2][r] * d2[r]; G[3][r] += d2[r]
    dd = d1 * (F(1) - h1 * h1)
    G[0] += np.outer(dd, x); G[1] += dd


def third(P, n_in, B, clip, ent):
    P = P.astype(F); B = B.astype(F); rows = len(B); C = F(0.9189385332046727)
    pi_, at = cut(P, 0, n_in, 5); ls = P[at:at + 5]; vf_, _ = cut(P, at + 5, n_in, 1)
    gp = [np.zeros_like(x) for x in pi_]; gl = np.zeros(5, F); gv = [np.zeros_like(x) for x in vf_]
    adv = B[:, n_in + 6].astype(np.float64); mean = sum(float(x) for x in adv) / rows
    spread = 0.0
    for x in adv:
        spread += (float(x) - mean) * (float(x) - mean)
    mean32 = F(mean); spread32 = F(math.sqrt(spread / (rows - 1))) + F(1e-8)
    low, high, each = F(1.0 - clip), F(1.0 + clip), F(1) / F(rows)
    lpi = 0.0; lv = 0.0
    for i in range(rows):
        x = B[i, :n_in]; a = B[i, n_in:n_in + 5]
        h1, h2, y = fwd(pi_, x)
        lp = F(0)
        for j in range(5):
            sd = e32(ls[j]); dd = a[j] - y[j]
            lp = lp + (F(0) - dd * dd / (F(2) * (sd * sd)) - l32(sd) - C)
        ratio = e32(lp - B[i, n_in + 5]); ad = (B[i, n_in + 6] - mean32) / spread32
        held = min(max(ratio, low), high); s1 = ratio * ad; s2 = held * ad; passed = F(0)
        if s1 < s2:
            lpi -= float(s1); passed = ad
        else:
            lpi -= float(s2)
            if low <= ratio <= high:
                passed = ad
        dlp = F(0) - passed * ratio * each
        dy = np.zeros(5, F)
        for j in range(5):
            sd = e32(ls[j]); z = (a[j] - y[j]) / sd
            dy[j] = dlp * z / sd; gl[j] = gl[j] + dlp * (z * z - F(1))
        back(pi_, gp, x, h1, h2, dy)
        h1, h2, y = fwd(vf_, x)
        e = y[0] - B[i, n_in + 7]; lv += float(F(0.5) * (e * e))
        back(vf_, gv, x, h1, h2, np.array([e * each], F))
    entropy = 0.0
    for j in range(5):
        entropy += float(F(0.5) + C + l32(e32(ls[j]))); gl[j] = gl[j] - F(ent)
    p32, v32, n32 = F(lpi / rows), F(lv / rows), F(entropy)
    return np.concatenate([[p32, v32, n32, p32 + v32 - F(ent) * n32]] + [g.reshape(-1) for g in gp] + [gl] + [g.reshape(-1) for g in gv]).astype(np.float64)


with np.errstate(all="ignore"):
    for n_in, rows, clip, ent, seed in ((8, 64, 0.2, 0.0, 21), (13, 300, 0.1, 0.01, 22)):
        pi, vf, log_std, params = nets(n_in, seed)
        b = batch(n_in, rows, pi, log_std, seed + 100)
        out = os.path.join(d, "o")
        done = run("loss", put("s", [n_in, clip, ent, 3e-4, 1e-5, 0.5, 1, 1, 0]), put("p", flat(params)), put("b", rows_of(b)), out)
        got = np.fromfile(out, "<f8") if done.returncode == 0 else np.zeros(1)
        want = third(flat(params), n_in, rows_of(b).astype(np.float64), clip, ent)
        differ = int(np.sum(got != want)) if got.shape == want.shape else -1
        say(differ == 0, "the loss and every gradient, %d inputs, %d rows: numpy's float32 in the same order, bit for bit (%d of %d differ)" % (n_in, rows, differ, want.size))

# generalised advantage estimation: c1_reach_ppo.py's loop on float32 arrays, bit for bit
rng = np.random.default_rng(7)
for T, N, GA, LA in ((120, 256, 0.99, 0.95), (1, 1, 0.99, 0.95), (7, 3, 0.99, 0.95), (40, 5, 0.995, 0.97)):
    rew = rng.normal(size=(T, N)).astype(F); done_ = (rng.random((T, N)) < 0.05).astype(F); val = rng.normal(size=(T + 1, N)).astype(F)
    adv = np.zeros((T, N), F); g = np.zeros(N, F)
    for t in reversed(range(T)):
        nonterm = 1.0 - done_[t]
        delta = rew[t] + GA * val[t + 1] * nonterm - val[t]
        g = delta + GA * LA * nonterm * g; adv[t] = g
    ret = adv + val[:T]
    assert adv.dtype == F and ret.dtype == F
    want = np.concatenate([adv.reshape(-1), ret.reshape(-1)]).astype(np.float64)
    out = os.path.join(d, "o")
    inp = put("i", np.concatenate([rew.reshape(-1), done_.reshape(-1), val.reshape(-1)]))
    done = run("gae", put("s", [T, N, GA, LA, 1]), inp, out)
    got = np.fromfile(out, "<f8") if done.returncode == 0 else np.zeros(1)
    run("gae", put("s", [T, N, GA, LA]), inp, out)
    wide = np.fromfile(out, "<f8")
    say(np.array_equal(got, want) and (T == 1 or not np.array_equal(wide, want)), "advantages and returns of %d steps of %d environments (gamma %g, lambda %g) are the script's float32 loop, bit for bit" % (T, N, GA, LA))

# the trainer: one update of `reach_ppo train --f32 --dump`, gone over from the experience it leaves
class Gen:
    """lib/rl/draw.cho a second time (scripts/c2_loop.py holds it to the generator's published numbers)."""

    def __init__(self, seed):
        z = seed % 2147483647 + 1; self.s = []
        for _ in range(6):
            z = (z * 69069 + 12345) % 4294944443; self.s.append(z % 4294944442 + 1)
        for _ in range(20):
            self.unit()

    def unit(self):
        s_ = self.s; M1, M2 = 4294967087, 4294944443
        p1 = (1403580 * s_[1] - 810728 * s_[0]) % M1; s_[0], s_[1], s_[2] = s_[1], s_[2], p1
        p2 = (527612 * s_[5] - 1370589 * s_[3]) % M2; s_[3], s_[4], s_[5] = s_[4], s_[5], p2
        return ((p1 - p2) if p1 > p2 else (p1 - p2 + M1)) * 2.328306549295727688e-10

    def normal(self):
        u = self.unit(); v = self.unit()
        return math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * v)


if len(sys.argv) > 2:
    TRAIN = sys.argv[2]
    for held, n_in in ((False, 8), (True, 13)):
        E, T = 6, 20; w = n_in + 8; allr = E * T
        o32, o64 = os.path.join(d, "t32%d" % n_in), os.path.join(d, "t64%d" % n_in)
        os.makedirs(o32); os.makedirs(o64)
        opts = ["--seed", "3", "--updates", "1", "--envs", str(E), "--horizon", str(T), "--epochs", "1", "--dump"] + (["--held"] if held else [])
        r1 = subprocess.run([TRAIN, "train", o32] + opts + ["--f32"], capture_output=True, text=True)
        r2 = subprocess.run([TRAIN, "train", o64] + opts, capture_output=True, text=True)
        if r1.returncode != 0 or r2.returncode != 0:
            say(False, "`reach_ppo train --f32` failed: " + (r1.stderr + r2.stderr).strip()[:200]); continue
        rows = np.fromfile(os.path.join(o32, "rows.f64"), "<f8").reshape(allr, w); traj = np.fromfile(os.path.join(o32, "traj.f64"), "<f8")
        after = np.fromfile(os.path.join(o32, "policy.f64"), "<f8"); wide = np.fromfile(os.path.join(o64, "policy.f64"), "<f8")
        wrows = np.fromfile(os.path.join(o64, "rows.f64"), "<f8")
        say(single(rows) and single(traj) and single(after) and not single(wide) and not single(wrows) and after.shape == wide.shape,
            "`reach_ppo train --f32`, %d inputs: what was seen, drawn, rewarded and learnt are all binary32, and without --f32 they are not" % n_in)
        run("start", str(n_in), str(3 + 500000), os.path.join(d, "st"))
        P = np.fromfile(os.path.join(d, "st"), "<f8"); P32 = P.astype(F)
        pi_, at = cut(P32, 0, n_in, 5); ls = P32[at:at + 5]; vf_, _ = cut(P32, at + 5, n_in, 1)
        C = F(0.9189385332046727); R32 = rows.astype(F); lpbad = 0; vbad = 0; abad = 0; gen = Gen(3)
        vals = traj[2 * allr:]
        for i in range(allr):
            y = fwd(pi_, R32[i, :n_in])[2]; lp = F(0)
            for j in range(5):
                abad += int(y[j] + e32(ls[j]) * F(gen.normal()) != R32[i, n_in + j])
            for j in range(5):
                sd = e32(ls[j]); dd = R32[i, n_in + j] - y[j]
                lp = lp + (F(0) - dd * dd / (F(2) * (sd * sd)) - l32(sd) - C)
            lpbad += int(float(lp) != rows[i, n_in + 5])
            vbad += int(float(fwd(vf_, R32[i, :n_in])[2][0]) != vals[i])
        say(abad == 0 and lpbad == 0 and vbad == 0, "  each action is the float32 mean plus the spread times the generator's next normal, and each row's log-probability and value numpy's float32 ones, bit for bit (%d, %d and %d of %d rows differ)" % (abad, lpbad, vbad, allr))
        rew = traj[:allr].astype(F).reshape(T, E); done_ = traj[allr:2 * allr].astype(F).reshape(T, E); val = vals.astype(F).reshape(T + 1, E)
        adv = np.zeros((T, E), F); g = np.zeros(E, F)
        for t in reversed(range(T)):
            nonterm = 1.0 - done_[t]
            delta = rew[t] + 0.99 * val[t + 1] * nonterm - val[t]
            g = delta + 0.99 * 0.95 * nonterm * g; adv[t] = g
        ret = adv + val[:T]
        say(np.array_equal(rows[:, n_in + 6], adv.reshape(-1).astype(np.float64)) and np.array_equal(rows[:, n_in + 7], ret.reshape(-1).astype(np.float64)) and float(np.abs(adv).max()) > 0,
            "  the advantages and returns in the rows are the script's float32 loop on the rewards, ends and values, bit for bit")
        with np.errstate(all="ignore"):
            out3 = third(P, n_in, rows, 0.2, 0.0)
        g = out3[4:].astype(F); size = F(np.sqrt(np.sum(g.astype(np.float64) ** 2))); g = g * min(F(1.0), F(0.5) / (size + F(1e-6)))
        m = F(1 - 0.9) * g; v = F(1 - 0.999) * g * g
        want = (P32 + F(-3e-4 / (1 - 0.9)) * m / (np.sqrt(v) / F(np.sqrt(1 - 0.999)) + F(1e-5))).astype(np.float64)
        moved = float(np.max(np.abs(want - P32))); worst = float(np.max(np.abs(after - want))) / moved
        # the rows are met in an order drawn, so a gradient's sum is not this one's to the bit; and Adam's first step
        # is lr times the gradient's sign for all but the smallest gradients, which a last bit can turn
        near = float(np.mean(np.abs(after - want) < 0.01 * moved))
        say(near > 0.99 and worst <= 2.01 and moved > 1e-4, "  the parameters after the update's one step are numpy's float32 ones for %.2f%% of them to a hundredth of the step (%.1e)" % (100 * near, moved))
sys.exit(1 if bad else 0)
