"""Numerical checks for the explicit surface-area stability estimate for simplices inscribed in the unit sphere.

1. Identity: for x_i = H u_i + b (u_i a regular simplex of unit circumradius), the mean over k-faces of the squared ratio
   vol_k(face of S) / vol_k(regular face) equals E_k, the normalized elementary symmetric mean of the eigenvalues of H^T H.
2. Inequality: 1 - s >= d^2 / ((4 + n(n-1)) max(1, 4/(n-1))), s = surface area ratio, d = max_i |x_i - O u_i| with O the
   orthogonal polar factor of H (an upper bound for the deviation delta(S) of the paper, so this is the stronger
   statement).
3. The same with F_{k,lambda} (sum of lambda-powers of k-face volumes), constant max(1, 4/(k lambda)).
4. Sharpness of the exponent: moving one vertex by angle t along a great circle gives deficit = O(t^2) while
   delta(S) >= |centroid| ~ t/(n+1), so deficit / delta(S)^2 stays bounded above and no power below 2 can hold.
Usage: python -I check_surface_stability.py
"""
import itertools, math
import numpy as np

rng = np.random.default_rng(20261129)


def regular(n):
    m = n + 1
    E = np.eye(m) - np.ones((m, m)) / m
    # orthonormal basis of the zero-sum hyperplane
    Q, _ = np.linalg.qr(E[:, :n])
    U = math.sqrt(m / n) * (E @ Q)  # rows: u_i in R^n coordinates, |u_i| = 1
    return U


def kvol(P):
    """k-volume of the simplex with vertex rows P (k+1 rows)."""
    D = P[1:] - P[0]
    G = D @ D.T
    k = D.shape[0]
    return math.sqrt(max(np.linalg.det(G), 0.0)) / math.factorial(k)


def esym(lam, k):
    return sum(np.prod(c) for c in itertools.combinations(lam, k))


def face_vols(X, k):
    m = X.shape[0]
    return np.array([kvol(X[list(I)]) for I in itertools.combinations(range(m), k + 1)])


def random_inscribed(n, scale):
    U = regular(n)
    X = U + scale * rng.standard_normal(U.shape)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return U, X


def fit(U, X):
    """x_i = H u_i + b exactly (n+1 points, affine independent u)."""
    m, n = U.shape
    A = np.hstack([U, np.ones((m, 1))])
    sol = np.linalg.solve(A, X)  # (n+1) x n
    H = sol[:n].T
    b = sol[n]
    return H, b


worst_id = 0.0
worst_ratio = {}
count = 0
for n in (2, 3, 4, 5, 6):
    U = regular(n)
    reg = {k: face_vols(U, k) for k in range(1, n + 1)}
    for trial in range(400 if n <= 4 else 120):
        scale = [0.02, 0.1, 0.3, 1.0, 3.0][trial % 5]
        _, X = random_inscribed(n, scale)
        H, b = fit(U, X)
        assert np.allclose(U @ H.T + b, X)
        lam = np.linalg.eigvalsh(H.T @ H)
        assert abs(lam.mean() - (1 - b @ b)) < 1e-9
        W, sig, Vt = np.linalg.svd(H)
        O = W @ Vt
        d = np.max(np.linalg.norm(X - U @ O.T, axis=1))
        for k in range(1, n + 1):
            Ek = esym(lam, k) / math.comb(n, k)
            r = face_vols(X, k) / reg[k]
            worst_id = max(worst_id, abs(np.mean(r ** 2) - Ek))
            if k >= 2:
                for lamb in (0.5, 1.0, 2.0):
                    s = np.sum(r ** lamb) / len(r)
                    C = (4 + n * (n - 1)) * max(1.0, 4.0 / (k * lamb))
                    if d > 1e-12:
                        ratio = (1 - s) * C / d ** 2
                        key = (n, k, lamb)
                        worst_ratio[key] = min(worst_ratio.get(key, 9e9), ratio)
                    assert 1 - s >= d ** 2 / C - 1e-12, (n, k, lamb, s, d)
                    count += 1

print("identity mean r^2 = E_k: max error %.2e over n=2..6, all k" % worst_id)
print("inequality checked %d times, no violation" % count)
print("smallest (1-s) C / d^2 per (n, k, lambda) (>= 1 means the bound holds):")
for key in sorted(worst_ratio):
    print("  n=%d k=%d lambda=%.1f  %.4f" % (key + (worst_ratio[key],)))

# sharpness: one vertex along a great circle
print("one vertex moved by angle t, surface area (k=n-1, lambda=1): deficit / t^2")
for n in (3, 4, 5, 6, 7, 8):
    U = regular(n)
    reg = face_vols(U, n - 1)
    w = np.random.default_rng(7 + n).standard_normal(n)
    w -= (w @ U[0]) * U[0]
    w /= np.linalg.norm(w)
    for t in (1e-1, 1e-2, 1e-3):
        X = U.copy()
        X[0] = math.cos(t) * U[0] + math.sin(t) * w
        s = np.mean(face_vols(X, n - 1) / reg)
        # lower bound for delta(S): every regular unit simplex has centroid 0, so some vertex is at least
        # |centroid of X| from its partner under any similarity matching (circumradius stays 1)
        cen = np.linalg.norm(X.mean(axis=0))
        print("  n=%d t=%.0e  (1-s)/t^2 = %.5f   |centroid|/t = %.5f (1/(n+1) = %.5f)   (1-s)/|centroid|^2 = %.3f"
              % (n, t, (1 - s) / t ** 2, cen / t, 1 / (n + 1), (1 - s) / cen ** 2))
    print("    predicted (n-1)^2/(2n(n+1)) = %.5f" % ((n - 1) ** 2 / (2 * n * (n + 1))))
