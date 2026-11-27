import json, numpy as np, collections
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = json.load(open("results/sweep.json"))
def agg(tag, key, **f):
    v = [r[key] for r in R if r["tag"] == tag and all(r.get(k) == x for k, x in f.items())]
    return (np.mean(v), np.std(v)) if v else (np.nan, np.nan)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for a, c in [(0.1, "C3"), (0.5, "C1"), (100, "C0")]:
    for i, key in enumerate(["acc", "drift"]):
        m = [agg("fedavg", key, alpha=a, steps=E) for E in (1, 5, 20)]
        ax[i].errorbar([1, 5, 20], [x[0] for x in m], [x[1] for x in m], marker="o", color=c, label=f"α={a}", capsize=3)
for i, (t, y) in enumerate([("Test accuracy after 100 rounds", "accuracy"), ("Client drift (mean ‖Δk − Δ̄‖)", "drift")]):
    ax[i].set_xscale("log"); ax[i].set_xticks([1, 5, 20]); ax[i].set_xticklabels([1, 5, 20])
    ax[i].set_xlabel("local steps"); ax[i].set_title(t); ax[i].legend(); ax[i].grid(alpha=.3)
for C, c in [(0.5, "C3"), (2.0, "C0")]:
    sg = [0, 0.5, 1, 2, 4]; m = [agg("dp", "acc", clip=C, sigma=float(s)) for s in sg]
    ax[2].errorbar(sg, [x[0] for x in m], [x[1] for x in m], marker="o", color=c, label=f"clip C={C}", capsize=3)
ax[2].set_xlabel("noise multiplier σ"); ax[2].set_title("Client-level DP (α=0.5, 5 steps)"); ax[2].legend(); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig("results/summary.png", dpi=150)
# tables
rows = ["| α | steps | FedAvg acc | drift | best FedProx (μ) acc |", "|---|---|---|---|---|"]
for a in (0.1, 0.5, 100):
    for E in (1, 5, 20):
        m, s = agg("fedavg", "acc", alpha=a, steps=E); d = agg("fedavg", "drift", alpha=a, steps=E)[0]
        px = [(agg("fedprox", "acc", alpha=a, steps=E, mu=u)[0], u) for u in (0.01, 0.1, 1.0)]
        px = max(px) if not np.isnan(px[0][0]) else None
        rows.append(f"| {a} | {E} | {m:.3f} ± {s:.3f} | {d:.3f} | " + (f"{px[0]:.3f} ({px[1]})" if px else "-") + " |")
rows += ["", "| clip C | σ | ε (δ=1e-5, 100 rounds) | acc |", "|---|---|---|---|"]
from fedlab.core import rdp_epsilon
for C in (0.5, 2.0):
    for sg in (0, 0.5, 1, 2, 4):
        m, s = agg("dp", "acc", clip=C, sigma=float(sg))
        rows.append(f"| {C} | {sg} | {'∞' if sg == 0 else round(rdp_epsilon(sg, 100, 1e-5), 1)} | {m:.3f} ± {s:.3f} |")
open("results/tables.md", "w").write("\n".join(rows)); print("\n".join(rows))
