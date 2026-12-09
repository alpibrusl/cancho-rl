#!/usr/bin/env python3
"""A family of joint models for `c1_reach_ppo.py --models` (docs/design.md section 51): the fits given, each as it is,
and `extra` more, each a fit picked at random with every joint's five numbers moved by a step or none (delay 1 cycle,
gain 1 quarter, most ticks 4, dead band 3, offset 3). One model a line, 25 numbers.

    python3 scripts/c1_family.py <seed> <extra> <a file of 25 numbers> [more fits] > family.txt
"""
import random, sys

if len(sys.argv) < 4:
    print(__doc__); sys.exit(2)
random.seed(int(sys.argv[1])); extra = int(sys.argv[2])
fits = []
for path in sys.argv[3:]:
    m = [int(x) for x in open(path).read().split()]
    assert len(m) == 25, path
    if m not in fits:
        fits.append(m)
for m in fits:
    print(*m)
for _ in range(extra):
    m = list(random.choice(fits))
    for j in range(5):
        d, k, v, b, o = m[j * 5:j * 5 + 5]
        m[j * 5:j * 5 + 5] = [max(1, min(5, d + random.choice([-1, 0, 1]))), max(1, k + random.choice([-1, 0, 1])),
                              max(4, v + random.choice([-4, 0, 4])), max(0, b + random.choice([-3, 0, 3])),
                              o + random.choice([-3, 0, 3])]
    print(*m)
