"""Federated learning on non-IID Fashion-MNIST in pure NumPy.

Model: MLP 784-128-10. Algorithms: FedAvg, FedProx; optional client-level DP
(clip each client's model delta to norm C, add Gaussian noise to the average).
"""
import numpy as np

def load(root="data"):
    tr = np.load(f"{root}/fmnist_train.npz"); te = np.load(f"{root}/fmnist_test.npz")
    f = lambda X: (X.reshape(len(X), -1).astype(np.float32) / 255.0 - 0.286) / 0.353
    return f(tr["X"]), tr["y"], f(te["X"]), te["y"]

def dirichlet_partition(y, K, alpha, rng, min_size=10):
    """Label-skew split: each class is divided among K clients with Dir(alpha) proportions."""
    while True:
        idx = [[] for _ in range(K)]
        for c in np.unique(y):
            ids = rng.permutation(np.where(y == c)[0])
            p = rng.dirichlet(alpha * np.ones(K))
            cuts = (np.cumsum(p) * len(ids)).astype(int)[:-1]
            for k, part in enumerate(np.split(ids, cuts)):
                idx[k] += part.tolist()
        if min(len(i) for i in idx) >= min_size:
            return [np.array(i) for i in idx]

def init(rng, d=784, h=128, c=10):
    return [rng.normal(0, np.sqrt(2 / d), (d, h)).astype(np.float32), np.zeros(h, np.float32),
            rng.normal(0, np.sqrt(2 / h), (h, c)).astype(np.float32), np.zeros(c, np.float32)]

def forward(w, X):
    h = np.maximum(X @ w[0] + w[1], 0)
    return h, h @ w[2] + w[3]

def grad(w, X, y):
    h, z = forward(w, X)
    z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    p[np.arange(len(y)), y] -= 1; p /= len(y)
    gh = (p @ w[2].T) * (h > 0)
    return [X.T @ gh, gh.sum(0), h.T @ p, p.sum(0)]

def evaluate(w, X, y):
    _, z = forward(w, X)
    z = z - z.max(1, keepdims=True); lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return float(-lp[np.arange(len(y)), y].mean()), float((z.argmax(1) == y).mean())

flat = lambda w: np.concatenate([a.ravel() for a in w])
def unflat(v, like):
    out, i = [], 0
    for a in like:
        out.append(v[i:i + a.size].reshape(a.shape).astype(np.float32)); i += a.size
    return out

def local_update(w_g, X, y, steps, lr, bs, rng, mu=0.0):
    """`steps` minibatch SGD steps from the global model; mu>0 adds the FedProx proximal term."""
    w = [a.copy() for a in w_g]
    for _ in range(steps):
        b = rng.choice(len(y), min(bs, len(y)), replace=False)
        g = grad(w, X[b], y[b])
        for j in range(4):
            w[j] -= lr * (g[j] + mu * (w[j] - w_g[j]))
    return flat(w) - flat(w_g)

def rdp_epsilon(sigma, T, delta, orders=np.arange(2, 512)):
    """(eps, delta) for T compositions of the Gaussian mechanism with noise multiplier sigma
    (no subsampling: all clients participate every round), via Renyi DP."""
    rdp = T * orders / (2 * sigma ** 2)
    return float((rdp + np.log(1 / delta) / (orders - 1)).min())

def run(data, K=20, alpha=0.5, steps=5, rounds=60, lr=0.05, bs=32, mu=0.0,
        clip=None, sigma=0.0, seed=0, delta=1e-5):
    Xtr, ytr, Xte, yte = data
    rng = np.random.default_rng(seed)
    parts = dirichlet_partition(ytr, K, alpha, rng)
    w = init(rng); hist = []
    for r in range(rounds):
        wg = flat(w); deltas = []
        for k in range(K):
            d = local_update(w, Xtr[parts[k]], ytr[parts[k]], steps, lr, bs, rng, mu)
            if clip is not None:
                d = d * min(1.0, clip / (np.linalg.norm(d) + 1e-12))
            deltas.append(d)
        D = np.stack(deltas); mean = D.mean(0)
        # client drift: mean distance of client updates from their average
        drift = float(np.linalg.norm(D - mean, axis=1).mean())
        if sigma > 0:
            mean = mean + rng.normal(0, sigma * clip / K, mean.shape)
        w = unflat(wg + mean, w)
        if r % 5 == 4 or r == rounds - 1:
            loss, acc = evaluate(w, Xte, yte)
            hist.append((r + 1, loss, acc, drift))
    eps = rdp_epsilon(sigma, rounds, delta) if sigma > 0 else float("inf")
    return dict(hist=hist, acc=hist[-1][2], loss=hist[-1][1], drift=hist[-1][3], eps=eps)
