"""C2, step 3 (docs/design.md section 56): `reach_ppo targets` and `reach_ppo family`, the two things a round of
cancho-os's train/round.sh still asked of Python, gone over. A comparison helper: numpy for c1_reach_plan.py.

    python3 scripts/c2_targets.py build/reach_ppo <cancho-robot's reach_env> <cancho-robot's sim_driver>

targets: byte for byte the file scripts/c1_reach_plan.py --targets-only writes, over seeds and two models.
family: the fits first (one that repeats left out), every other line a step or none from a fit inside the bounds,
every step drawn at least once, the same seed the same lines, another seed other lines, and what is refused.
"""
import os, subprocess, sys, tempfile

ppo, env, driver = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
bad = 0


def check(what, ok):
    global bad
    print(("ok   " if ok else "FAIL ") + what)
    bad += 0 if ok else 1


SRC = "2 4 20 4 0 2 4 20 4 0 2 4 20 4 0 2 4 20 4 0 2 4 20 4 0"
FIT = "3 3 44 6 -3 2 5 32 3 3 1 4 24 0 0 5 1 4 9 -6 2 4 20 4 0"
with tempfile.TemporaryDirectory() as d:
    for model, zone in (("", []), (FIT, []), ("", ["--basket"]), (FIT, ["--basket"])):
        same = True
        for seed in (0, 1, 50000, 50700, 123456789):
            more = (["--model", model] if model else []) + zone
            subprocess.run([sys.executable, os.path.join(here, "c1_reach_plan.py"), "scripted", env, driver, str(seed), "6",
                            "4", "-101", "96", "-95", "8", d, "P", "--targets-only"] + more, check=True, capture_output=True)
            r = subprocess.run([ppo, "targets", str(seed), "6", os.path.join(d, "C.targets")] + more)
            a = open(os.path.join(d, "P.targets"), "rb").read(); b = open(os.path.join(d, "C.targets"), "rb").read()
            same = same and r.returncode == 0 and a == b and a.count(b"\n") == 6
        check("targets: the file c1_reach_plan.py writes, five seeds, %s%s" % ("a fitted model" if model else "the source's model", ", over the basket" if zone else ""), same)
    # round 6's first targets (cancho-os docs/rounds.md), as its Python wrote them on 2026-12-11 and the arm reached them
    R6 = "4 4 16 6 -3 3 3 12 3 0 3 4 16 10 12 3 3 16 6 3 3 4 16 10 0"
    r = subprocess.run([ppo, "targets", "60000", "2", os.path.join(d, "C.targets"), "--model", R6, "--basket"])
    check("targets: round 6's own, seed 60000", r.returncode == 0 and open(os.path.join(d, "C.targets")).read() == "0\t0\t156617\t-57998\t129243\t0\n1\t0\t145412\t-48377\t105910\t0\n")
    a = open(os.path.join(d, "C.targets")).read()
    subprocess.run([ppo, "targets", "60000", "2", os.path.join(d, "C.targets"), "--model", R6])
    check("targets: and they are not stage 0's for that seed", open(os.path.join(d, "C.targets")).read() != a)
    r = subprocess.run([ppo, "targets", "1", "6", os.path.join(d, "C.targets"), "--basket", "--model", FIT], capture_output=True)
    check("targets: --basket before --model is refused", r.returncode == 2)
    r = subprocess.run([ppo, "targets", "1", "0", os.path.join(d, "C.targets")], capture_output=True)
    check("targets: no targets is refused", r.returncode == 2)
    r = subprocess.run([ppo, "targets", "1", "6", os.path.join(d, "C.targets"), "--model", "1 2 3"], capture_output=True)
    check("targets: a model that is not one is refused", r.returncode == 2)

    f1 = os.path.join(d, "a.txt"); f2 = os.path.join(d, "b.txt"); f3 = os.path.join(d, "c.txt")
    open(f1, "w").write(SRC + "\n"); open(f2, "w").write(FIT + "\n"); open(f3, "w").write("1 2 3\n")

    def fam(*args):
        r = subprocess.run([ppo, "family"] + [str(x) for x in args], capture_output=True, text=True)
        return r.returncode, [[int(x) for x in l.split()] for l in r.stdout.splitlines()]

    fits = [[int(x) for x in SRC.split()], [int(x) for x in FIT.split()]]
    code, rows = fam(7, 60, f1, f2, f1)
    check("family: the fits first, the one given twice once, then 60 more", code == 0 and len(rows) == 62 and rows[:2] == fits)
    STEP = [1, 1, 4, 3, 3]; LOW = [1, 1, 4, 0, None]; HIGH = [5, None, None, None, None]

    def near(m):
        """the steps of m from a fit it may come from: a list of 25, or None"""
        for f in fits:
            steps = []
            for q in range(25):
                k = q % 5
                opts = [s for s in (-1, 0, 1)
                        if m[q] == max(LOW[k] if LOW[k] is not None else -10**9, min(HIGH[k] if HIGH[k] is not None else 10**9, f[q] + s * STEP[k]))]
                if not opts:
                    break
                steps.append(opts)
            else:
                return steps
        return None
    all_near = [near(m) for m in rows[2:]]
    check("family: every other line is a step or none from a fit, inside the bounds", all(s is not None for s in all_near))
    seen = set()
    for s in all_near:
        for q, opts in enumerate(s or []):
            if len(opts) == 1:
                seen.add((q % 5, opts[0]))
    check("family: each of the five numbers moved down, kept and moved up at least once", len(seen) == 15)
    check("family: both fits drawn from", any(m[0] in (2, 3, 4) and m[2] >= 40 for m in rows[2:]) and any(m[2] <= 24 for m in rows[2:]))
    check("family: the same seed, the same lines", fam(7, 60, f1, f2, f1) == (code, rows))
    check("family: another seed, other lines", fam(8, 60, f1, f2)[1][2:] != rows[2:])
    check("family: 65 models are refused", fam(7, 63, f1, f2)[0] == 2 and fam(7, 62, f1, f2)[0] == 0)
    check("family: a file that is not a model is refused", fam(7, 5, f1, f3)[0] == 2)
    check("family: no extra is the fits alone", fam(7, 0, f2, f1) == (0, [fits[1], fits[0]]))
print("%d failed" % bad)
sys.exit(1 if bad else 0)
