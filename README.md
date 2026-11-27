# fed-hetero-dp

Federated learning under label-skew heterogeneity and client-level differential privacy,
in pure NumPy (MLP 784-128-10, Fashion-MNIST, 20 clients, all participating, 100 rounds, 3 seeds).

* Non-IID split: per-class Dirichlet(α), α ∈ {0.1, 0.5, 100}.
* Local work: E ∈ {1, 5, 20} minibatch SGD steps (batch 32, lr 0.05) per round; FedAvg and FedProx (μ ∈ {0.01, 0.1, 1}).
* Drift metric: mean ‖Δ_k − Δ̄‖ over clients per round.
* DP: clip each client update to norm C, add N(0, (σC/K)²) to the average; ε from the Rényi accountant for the Gaussian mechanism (no subsampling, δ = 1e-5).

Run: `python sweep.py && python plot.py` (data in `data/*.npz`, from the Hugging Face Fashion-MNIST parquet). Tests: `pytest tests`.
Results: `results/summary.png`, `results/tables.md`, raw `results/sweep.json`.

Limitations: 20 clients make user-level DP weak (large ε at usable accuracy); all-client participation (no subsampling amplification);
one fixed lr and rounds budget (more local steps = more total compute); a small MLP, not a CNN.
