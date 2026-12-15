"""C2, step 1 (docs/design.md section 50): the PPO update in cancho (`ppo`, lib/rl/ppo.cho) against torch's, in float64.
A comparison helper: torch is the second implementation here and nothing of the package needs it.

  python3 scripts/c2_update.py build/ppo

The torch side is scripts/c1_reach_ppo.py's update, line for line, on float64 tensors: the same networks, the same
loss, clip_grad_norm_ and torch.optim.Adam. The batches are made so that every branch of the clipped surrogate is
taken (ratios below, inside and above the clip, advantages of both signs), which the script counts and checks."""
import os, subprocess, sys, tempfile
import numpy as np
import torch
import torch.nn as nn

PPO = sys.argv[1]
torch.set_default_dtype(torch.float64)
bad = 0
d = tempfile.mkdtemp(prefix="c2_")


def say(ok, text):
    global bad
    print(("ok   " if ok else "FAIL ") + text)
    bad += 0 if ok else 1


def put(name, x):
    p = os.path.join(d, name); np.asarray(x, dtype="<f8").reshape(-1).tofile(p); return p


def run(*args):
    return subprocess.run([PPO] + list(args), capture_output=True, text=True)


def nets(n_in, seed):
    torch.manual_seed(seed)
    def mlp(out):
        return nn.Sequential(nn.Linear(n_in, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, out))
    pi, vf = mlp(5), mlp(1)
    log_std = nn.Parameter(torch.full((5,), -0.5) + 0.1 * torch.randn(5))
    return pi, vf, log_std, list(pi.parameters()) + [log_std] + list(vf.parameters())


def flat(ts):
    return torch.cat([t.detach().reshape(-1) for t in ts]).numpy()


def batch(n_in, rows, pi, log_std, seed):
    """Observations, actions from a policy a little away from `pi`, their log-probability under one further away."""
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(rows, n_in, generator=g)
    with torch.no_grad():
        mean = pi(obs)
        act = mean + (log_std.exp() * 1.3) * torch.randn(rows, 5, generator=g)
        logp = torch.distributions.Normal(mean + 0.05 * torch.randn(rows, 5, generator=g), (log_std + 0.05).exp()).log_prob(act).sum(-1)
    adv = torch.randn(rows, generator=g) * 2.0 + 0.3
    ret = torch.randn(rows, generator=g)
    return obs, act, logp, adv, ret


def loss_of(pi, vf, log_std, b, clip, ent):
    obs, act, logp, adv, ret = b
    dist = torch.distributions.Normal(pi(obs), log_std.exp())
    lp = dist.log_prob(act).sum(-1)
    ad = (adv - adv.mean()) / (adv.std() + 1e-8)
    ratio = (lp - logp).exp()
    loss_pi = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad).mean()
    loss_v = 0.5 * (vf(obs).squeeze(-1) - ret).pow(2).mean()
    entropy = dist.entropy().sum(-1).mean()
    return loss_pi, loss_v, entropy, loss_pi + loss_v - ent * entropy, ratio.detach(), ad


def rel(a, b):
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


for n_in, rows, clip, ent, seed in ((8, 512, 0.2, 0.0, 1), (13, 512, 0.2, 0.01, 2), (13, 4096, 0.1, 0.0, 3), (8, 2, 0.2, 0.0, 4), (1, 64, 0.3, 0.5, 5)):
    pi, vf, log_std, params = nets(n_in, seed)
    b = batch(n_in, rows, pi, log_std, seed + 100)
    lpi, lv, e, whole, ratio, ad = loss_of(pi, vf, log_std, b, clip, ent)
    for p in params:
        p.grad = None
    whole.backward()
    want = np.concatenate([[lpi.item(), lv.item(), e.item(), whole.item()], flat([p.grad for p in params])])
    low, high = int((ratio < 1 - clip).sum()), int((ratio > 1 + clip).sum())
    name = "%d inputs, %d rows, clip %.1f, entropy %.2f (ratios: %d below, %d inside, %d above the clip)" % (n_in, rows, clip, ent, low, rows - low - high, high)
    sp = put("s", [n_in, clip, ent, 3e-4, 1e-5, 0.5, 1, 0, 0]); pp = put("p", flat(params)); bp = put("b", torch.cat([b[0], b[1], b[2][:, None], b[3][:, None], b[4][:, None]], 1).numpy())
    out = os.path.join(d, "o")
    done = run("loss", sp, pp, bp, out)
    if done.returncode != 0:
        say(False, name + ": the tool failed: " + done.stderr.strip()[:200]); continue
    got = np.fromfile(out, "<f8")
    ok = got.shape == want.shape and rel(got[:4], want[:4]) < 1e-12 and rel(got[4:], want[4:]) < 1e-10
    say(ok, "the loss's four numbers and every gradient are torch's: " + name + (": worst %.1e and %.1e" % (rel(got[:4], want[:4]), rel(got[4:], want[4:])) if got.shape == want.shape else ": %d numbers for %d" % (got.size, want.size)))
    if rows >= 512:
        say(low > rows // 20 and high > rows // 20 and rows - low - high > rows // 20 and int((ad > 0).sum()) > rows // 4 and int((ad < 0).sum()) > rows // 4,
            "  that batch takes every branch of the clipped surrogate")

for n_in, rows, steps, lr, most, seed in ((8, 256, 25, 3e-4, 0.5, 11), (13, 256, 25, 1e-2, 0.5, 12), (8, 128, 10, 3e-4, 1e6, 13)):
    pi, vf, log_std, params = nets(n_in, seed)
    b = batch(n_in, rows, pi, log_std, seed + 100)
    sp = put("s", [n_in, 0.2, 0.0, lr, 1e-5, most, steps, 0, 0]); pp = put("p", flat(params)); bp = put("b", torch.cat([b[0], b[1], b[2][:, None], b[3][:, None], b[4][:, None]], 1).numpy())
    start = flat(params).copy()
    opt = torch.optim.Adam(params, lr=lr, eps=1e-5)
    norms = []
    for _ in range(steps):
        whole = loss_of(pi, vf, log_std, b, 0.2, 0.0)[3]
        opt.zero_grad(); whole.backward(); norms.append(float(nn.utils.clip_grad_norm_(params, most))); opt.step()
    want = np.concatenate([flat(params), norms])
    out = os.path.join(d, "o")
    done = run("steps", sp, pp, bp, out)
    got = np.fromfile(out, "<f8") if done.returncode == 0 else np.zeros(1)
    n = len(start)
    moved = float(np.max(np.abs(want[:n] - start)))
    ok = got.shape == want.shape and float(np.max(np.abs(got[:n] - want[:n]))) < 1e-9 * moved and rel(got[n:], want[n:]) < 1e-9
    clipped = sum(1 for x in norms if x > most)
    say(ok and moved > 1e-3, "%d updates in a row (Adam, lr %g; the norm clipped in %d of them), %d inputs: the parameters after are torch's to 1e-9 of how far they moved (%.2g), and each norm" % (steps, lr, clipped, n_in, moved))

# generalised advantage estimation: c1_reach_ppo.py's loop, in float64
rng = np.random.default_rng(7)
for T, N in ((120, 256), (1, 1), (7, 3)):
    rew = rng.normal(size=(T, N)); done_ = (rng.random((T, N)) < 0.05).astype(np.float64); val = rng.normal(size=(T + 1, N))
    adv = np.zeros((T, N)); g = np.zeros(N)
    for t in reversed(range(T)):
        nonterm = 1.0 - done_[t]
        delta = rew[t] + 0.99 * val[t + 1] * nonterm - val[t]
        g = delta + 0.99 * 0.95 * nonterm * g; adv[t] = g
    want = np.concatenate([adv.reshape(-1), (adv + val[:T]).reshape(-1)])
    out = os.path.join(d, "o")
    done = run("gae", put("s", [T, N, 0.99, 0.95]), put("i", np.concatenate([rew.reshape(-1), done_.reshape(-1), val.reshape(-1)])), out)
    got = np.fromfile(out, "<f8") if done.returncode == 0 else np.zeros(1)
    say(got.shape == want.shape and rel(got, want) < 1e-12, "advantages and returns of %d steps of %d environments, %d episodes ended, are the reference loop's" % (T, N, int(done_.sum())))

# what it refuses
pi, vf, log_std, params = nets(8, 1); b = batch(8, 4, pi, log_std, 1)
good = [put("s", [8, 0.2, 0, 3e-4, 1e-5, 0.5, 1, 0, 0]), put("p", flat(params)), put("b", torch.cat([b[0], b[1], b[2][:, None], b[3][:, None], b[4][:, None]], 1).numpy())]
out = os.path.join(d, "r")
cases = {"a policy of other inputs": [good[0], put("p2", flat(nets(13, 1)[3])), good[2]], "one row": [good[0], good[1], put("b1", np.zeros(16))], "a batch cut short": [good[0], good[1], put("b2", np.zeros(47))],
         "eight settings": [put("s2", np.zeros(8)), good[1], good[2]], "no inputs": [put("s3", [0, 0.2, 0, 3e-4, 1e-5, 0.5, 1, 0, 0]), good[1], good[2]], "a file that is not there": [good[0], os.path.join(d, "none"), good[2]]}
wrong = [k for k, v in cases.items() if run("loss", *v, out).returncode != 2 or os.path.exists(out)]
wrong += ["no command"] if run().returncode != 2 else []
wrong += ["gae of the wrong length"] if run("gae", put("s4", [3, 2, 0.99, 0.95]), put("i2", np.zeros(13)), out).returncode != 2 else []
say(not wrong and run("loss", *good, out).returncode == 0, "eight things that are not an update are refused with status 2 and nothing written" + (": " + ", ".join(wrong) if wrong else ""))

# threads (lib/rl/par.cho, docs/design.md section 59): the ninth setting shares the rows' forward passes over that
# many threads, and every file is the one written without them, byte for byte
differ = []
for n_in, rows, steps, seed in ((8, 517, 6, 31), (13, 4096, 2, 32), (8, 5, 3, 33), (13, 2, 3, 34)):
    pi, vf, log_std, params = nets(n_in, seed)
    b = batch(n_in, rows, pi, log_std, seed + 100)
    pp = put("p", flat(params)); bp = put("b", torch.cat([b[0], b[1], b[2][:, None], b[3][:, None], b[4][:, None]], 1).numpy())
    plain = {}
    for cmd in ("loss", "steps"):
        o = os.path.join(d, "t0" + cmd); run(cmd, put("s", [n_in, 0.2, 0.01, 3e-4, 1e-5, 0.5, steps, 0, 0]), pp, bp, o); plain[cmd] = open(o, "rb").read()
    for threads in (1, 2, 3, 5, 8):
        for cmd in ("loss", "steps"):
            o = os.path.join(d, "tn"); done = run(cmd, put("s", [n_in, 0.2, 0.01, 3e-4, 1e-5, 0.5, steps, 0, threads]), pp, bp, o)
            if done.returncode != 0 or open(o, "rb").read() != plain[cmd] or len(plain[cmd]) < 32:
                differ.append("%s, %d inputs, %d rows, %d threads" % (cmd, n_in, rows, threads))
say(not differ, "with 1, 2, 3, 5 and 8 threads the loss, every gradient and the parameters after some updates are the bytes written with none (4,096, 517, 5 and 2 rows)" + (": " + "; ".join(differ[:4]) if differ else ""))
out = os.path.join(d, "r9")
say(run("loss", put("s", [8, 0.2, 0, 3e-4, 1e-5, 0.5, 1, 0, 9]), good[1], good[2], out).returncode == 2 and run("loss", put("s", [8, 0.2, 0, 3e-4, 1e-5, 0.5, 1, 1, 2]), good[1], good[2], out).returncode == 2
    and not os.path.exists(out), "nine threads, and threads in binary32, are refused")
sys.exit(1 if bad else 0)
