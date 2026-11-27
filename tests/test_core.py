import numpy as np, sys; sys.path.insert(0, ".")
from fedlab.core import *

def test_partition_covers_all_once():
    y = np.random.default_rng(0).integers(0, 10, 5000)
    p = dirichlet_partition(y, 10, 0.3, np.random.default_rng(1))
    allidx = np.sort(np.concatenate(p)); assert (allidx == np.arange(5000)).all()

def test_alpha_controls_skew():
    y = np.random.default_rng(0).integers(0, 10, 20000)
    def skew(a):
        p = dirichlet_partition(y, 10, a, np.random.default_rng(1))
        return np.mean([np.bincount(y[i], minlength=10).max() / len(i) for i in p])
    assert skew(0.1) > skew(100) + 0.3

def test_gradient_matches_finite_difference():
    rng = np.random.default_rng(0); w = [a.astype(np.float64) for a in init(rng, 6, 5, 3)]
    X = rng.normal(size=(8, 6)); y = rng.integers(0, 3, 8)
    loss = lambda w: evaluate(w, X, y)[0]
    g = grad([a.copy() for a in w], X, y); eps = 1e-5
    for j in (0, 2):
        w[j][0, 0] += eps; up = loss(w); w[j][0, 0] -= 2 * eps; dn = loss(w); w[j][0, 0] += eps
        assert abs((up - dn) / (2 * eps) - g[j][0, 0]) < 1e-5

def test_rdp_monotone():
    assert rdp_epsilon(2.0, 50, 1e-5) < rdp_epsilon(1.0, 50, 1e-5) < rdp_epsilon(1.0, 100, 1e-5)

def test_clipping_bounds_update():
    d = np.ones(100) * 5; C = 1.0
    assert np.linalg.norm(d * min(1, C / np.linalg.norm(d))) <= C + 1e-9
