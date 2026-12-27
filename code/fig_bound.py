"""Figure: the bound F_3, random Jacobi matrices with a_3 = 1, and the explicit extremal matrices."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = 3
rng = np.random.default_rng(20261227)


def variance(diag, off, t):
    J = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    w, v = np.linalg.eigh(J)
    U = (v * np.exp(1j * t * w)) @ v.T
    return float(np.sum(np.abs(U[N:, :N]) ** 2))


def F(x, m):
    return np.max([k * np.sin(np.minimum(x / k, np.pi / 2)) ** 2 for k in range(1, m + 1)], axis=0)


def jacobi_of_measure(points, weights):
    n = len(points)
    Q = np.zeros((n, n))
    a, b = np.zeros(n - 1), np.zeros(n)
    q = np.sqrt(weights / weights.sum())
    for j in range(n):
        Q[:, j] = q
        r = points * q
        b[j] = q @ r
        r = r - Q[:, : j + 1] @ (Q[:, : j + 1].T @ r)
        r = r - Q[:, : j + 1] @ (Q[:, : j + 1].T @ r)
        if j < n - 1:
            a[j] = np.linalg.norm(r)
            q = r / a[j]
    return b, a


xs, vs = [], []
for _ in range(6000):
    M = 8
    a = np.exp(rng.uniform(-3, 1.2, M - 1))
    a[N - 1] = 1.0
    b = rng.normal(0, rng.uniform(0, 1.5), M)
    t = rng.uniform(0, 6.0)
    xs.append(t)
    vs.append(variance(b, a, t))
xs, vs = np.array(xs), np.array(vs)
assert np.all(vs <= F(xs, N) + 1e-9), "a random matrix beats the bound"

ex, ev = [], []
for x in np.linspace(0.25, N * np.pi / 2 - 0.05, 19):
    t = x
    k = max(range(1, N + 1), key=lambda j: j * np.sin(min(x / j, np.pi / 2)) ** 2)
    if x / k >= np.pi / 2 - 1e-9:
        continue
    phi = np.full(k, x / k)
    lam = 2 * np.pi * np.arange(k) / t
    gam = (2 * np.pi * np.arange(k) - 2 * phi) / t
    Z = np.concatenate([lam, gam])
    wt = np.array([1.0 / np.abs(np.prod(z - np.delete(Z, i))) for i, z in enumerate(Z)])
    b, a = jacobi_of_measure(Z, wt)
    assert abs(a[k - 1] - 1.0) < 1e-8, (x, k, a[k - 1])
    J = np.diag(b) + np.diag(a, 1) + np.diag(a, -1)
    w, v = np.linalg.eigh(J)
    U = (v * np.exp(1j * t * w)) @ v.T
    val = float(np.sum(np.abs(U[k:, :k]) ** 2))
    assert abs(val - k * np.sin(x / k) ** 2) < 1e-8, (x, k, val)
    ex.append(x)
    ev.append(val)

x = np.linspace(0, 6, 1200)
kap = np.max(np.sin(x[1:]) ** 2 / x[1:])
plt.figure(figsize=(6.2, 3.7))
plt.plot(xs, vs, ".", ms=1.4, color="0.6", label="random matrices, $N=3$", rasterized=False)
for m, ls in ((1, ":"), (2, "--"), (3, "-")):
    plt.plot(x, F(x, m), ls, color="black", lw=1.1, label="$F_%d$" % m)
plt.plot(x, kap * x, "-.", color="tab:red", lw=0.9, label=r"$\kappa x$")
plt.plot(ex, ev, "o", ms=4, mfc="none", color="tab:blue", label="extremal matrices")
plt.xlim(0, 6)
plt.ylim(0, 3.15)
plt.xlabel("$x=a_N|t|$")
plt.ylabel("$V_N(J,t)$")
plt.legend(fontsize=8, frameon=False, loc="upper left")
plt.tight_layout()
plt.savefig("fig_bound.pdf", metadata={"CreationDate": None})
print("samples", len(vs), "extremal points", len(ex), "max ratio", float(np.max(vs / F(xs, N))))
