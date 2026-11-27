# fed-hetero-dp

A small federated learning study in pure NumPy: how label skew, local steps and client-level DP affect FedAvg/FedProx.

## Method
- Fashion-MNIST, MLP (784-128-10), 20 clients, 100 rounds, 3 seeds.
- Non-IID split with Dirichlet(α), α ∈ {0.1, 0.5, 100}; 1, 5 or 20 local SGD steps per round.
- FedProx with μ ∈ {0.01, 0.1, 1}.
- DP: clip each client update to norm C, add Gaussian noise to the average; ε from a Rényi accountant (δ = 1e-5).

## Results
- Client drift grows with local steps and with skew, but costs little accuracy: at 20 steps, α=0.1 gets 83.5% vs 86.5% near-IID.
- FedProx gave no real gain over FedAvg.
- DP is expensive with only 20 clients: 83.5% → 78.4% at σ=0.5, 58% at σ=4 (ε≈15).
- Tighter clipping beats looser at equal σ (78.4% vs 69.0%), since noise scales with C.

![summary](results/summary.png)

Full tables: `results/tables.md`. Run: `python sweep.py && python plot.py` (`pytest tests` for tests).

Caveats: small MLP, one learning rate, no client subsampling.
