import json, sys, itertools, numpy as np
from fedlab.core import load, run
data = load(); R = 100; seeds = [0, 1, 2]; out = []
def go(tag, **kw):
    for s in seeds:
        r = run(data, rounds=R, seed=s, **kw); r.update(tag=tag, seed=s, **kw); out.append(r)
        print(tag, kw, s, round(r["acc"], 4), round(r["drift"], 3), flush=True)
for a, E in itertools.product([0.1, 0.5, 100], [1, 5, 20]):
    go("fedavg", alpha=a, steps=E)
for a, E in itertools.product([0.1, 0.5], [5, 20]):
    for mu in [0.01, 0.1, 1.0]:
        go("fedprox", alpha=a, steps=E, mu=mu)
for C in [0.5, 2.0]:
    for sg in [0.0, 0.5, 1.0, 2.0, 4.0]:
        go("dp", alpha=0.5, steps=5, clip=C, sigma=sg)
json.dump(out, open("results/sweep.json", "w"))
