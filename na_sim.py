"""N-a pure simulation: readout regression on a reservoir whose spectral radius is rho = 1 - c/T.

E1  fit to targets that are independent of the reservoir input, by spectrum design, radius and target type
E2  detuning profile: target with a unit root at angle theta1 + delta/T, reservoir critical pair at theta1
E3  linear versus tanh as T grows (does saturation remove the spurious fit?)
E4  memory capacity in sample and on fresh data

Spectrum designs (N = 20, W = Q Lambda Q' with Q Haar orthogonal unless stated):
  orth_real    all eigenvalues on the circle of radius rho, including +rho and -rho
  orth_cplx    all eigenvalues on the circle of radius rho, none real
  single_real  +rho is the only critical eigenvalue, the rest have modulus in (0.2, 0.8) rho
  single_cplx  one complex pair of modulus rho, the rest have modulus in (0.2, 0.8) rho
  gauss        i.i.d. Gaussian matrix rescaled to spectral radius rho (non-normal); rows are split by leading eigenvalue type
"""
import json
import sys
import time

import numpy as np
from scipy import stats

SEED = 20261220
rng = np.random.default_rng(SEED)
T0 = time.time()
OUT = {}
N = 20


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def haar():
    q, r = np.linalg.qr(rng.standard_normal((N, N)))
    return q * np.sign(np.diag(r))


def normal_w(real_eigs, pairs):
    lam = np.zeros((N, N))
    i = 0
    for a in real_eigs:
        lam[i, i] = a
        i += 1
    for m, th in pairs:
        lam[i:i + 2, i:i + 2] = m * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        i += 2
    assert i == N
    q = haar()
    return q @ lam @ q.T, q[:, 0]


def make_w(design):
    """Returns W with spectral radius 1, class of the leading eigenvalue, angle used for the resonant target, leading direction."""
    ang = lambda k: rng.uniform(0.15 * np.pi, 0.85 * np.pi, k)
    inner = lambda k: list(zip(rng.uniform(0.2, 0.8, k), rng.uniform(0.1 * np.pi, 0.9 * np.pi, k)))
    if design == "orth_real":
        th = ang(9)
        w, q1 = normal_w([1.0, -1.0], [(1.0, t) for t in th])
        return w, "real+", th[0], q1
    if design == "orth_cplx":
        th = ang(10)
        w, q1 = normal_w([], [(1.0, t) for t in th])
        return w, "complex", th[0], q1
    if design == "single_real":
        w, q1 = normal_w([1.0, rng.uniform(-0.7, 0.7)], inner(9))
        return w, "real+", 0.0, q1
    if design == "single_cplx":
        th = ang(1)[0]
        w, q1 = normal_w([], [(1.0, th)] + inner(9))
        return w, "complex", th, q1
    if design == "gauss":
        g = rng.standard_normal((N, N))
        ev = np.linalg.eigvals(g)
        lead = ev[np.argmax(np.abs(ev))]
        w = g / np.abs(lead)
        if abs(lead.imag) < 1e-10:
            return (w, "real+", 0.0, None) if lead.real > 0 else (w, "real-", np.pi, None)
        return w, "complex", abs(np.angle(lead)), None
    raise ValueError(design)


def states(design, rho, L, nonlin=False, in_scale=1.0, n_w=20, r_per_w=25):
    """Simulates n_w reservoirs with r_per_w input paths each; returns states (R, L, N), inputs (R, L) and per-path metadata."""
    burn = int(min(max(20 / (1 - rho), 200), 40000))
    ws, cls, angs, q1s = [], [], [], []
    for _ in range(n_w):
        w, c, a, q1 = make_w(design)
        ws.append(rho * w)
        cls.append(c)
        angs.append(a)
        q1s.append(np.zeros(N) if q1 is None else q1)
    wt = np.stack(ws).transpose(0, 2, 1)
    v = rng.standard_normal((n_w, 1, N)) / np.sqrt(N)
    u = rng.standard_normal((n_w, r_per_w, burn + L))
    x = np.zeros((n_w, r_per_w, N))
    out = np.empty((n_w, r_per_w, L, N))
    for t in range(burn + L):
        x = x @ wt + in_scale * u[:, :, t, None] * v
        if nonlin:
            x = np.tanh(x)
        if t >= burn:
            out[:, :, t - burn] = x
    rep = lambda a: np.repeat(np.asarray(a), r_per_w, axis=0)
    return out.reshape(-1, L, N), u[:, :, burn:].reshape(-1, L), rep(cls), rep(angs), rep(np.stack(q1s))


class Readout:
    """Least squares with intercept on standardised states; directions below 1e-10 of the top eigenvalue are dropped."""

    def __init__(self, X):
        self.mx = X.mean(1, keepdims=True)
        Xc = X - self.mx
        self.sd = np.sqrt((Xc ** 2).mean(1, keepdims=True))
        self.Xs = Xc / self.sd
        lam, V = np.linalg.eigh(self.Xs.transpose(0, 2, 1) @ self.Xs)
        keep = lam > 1e-10 * lam[:, -1:]
        self.rank = keep.sum(1)
        self.P = (V * np.where(keep, 1 / np.where(keep, lam, 1.0), 0.0)[:, None, :]) @ V.transpose(0, 2, 1)

    def fit(self, y):
        my = y.mean(1, keepdims=True)
        yc = y - my
        b = (self.P @ (self.Xs.transpose(0, 2, 1) @ yc[..., None]))[..., 0]
        res = yc - (self.Xs @ b[..., None])[..., 0]
        return b, my, 1 - (res ** 2).sum(1) / (yc ** 2).sum(1)

    def predict(self, Xnew, b, my):
        return (((Xnew - self.mx) / self.sd) @ b[..., None])[..., 0] + my


def unit_root_target(L, phi):
    """Independent process with a unit root at angle phi (one row per entry of phi): phi = 0 is a random walk."""
    R = len(phi)
    e = rng.standard_normal((R, L))
    t = np.arange(1, L + 1)[None, :]
    out = np.empty((R, L))
    z = np.isclose(phi, 0.0)
    p = np.isclose(phi, np.pi)
    c = ~(z | p)
    out[z] = np.cumsum(e[z], 1)
    sgn = (-1.0) ** t
    out[p] = sgn * np.cumsum(sgn * e[p], 1)
    ph = phi[c][:, None]
    a = np.cumsum(np.cos(t * ph) * e[c], 1)
    b = np.cumsum(np.sin(t * ph) * e[c], 1)
    out[c] = (np.sin((t + 1) * ph) * a - np.cos((t + 1) * ph) * b) / np.sin(ph)
    return out


def ar_target(R, L, a):
    e = rng.standard_normal((R, L))
    y = np.empty((R, L))
    y[:, 0] = e[:, 0] / np.sqrt(1 - a * a)
    for t in range(1, L):
        y[:, t] = a * y[:, t - 1] + e[:, t]
    return y


def evaluate(ro, Xte, y, T):
    b, my, r2 = ro.fit(y[:, :T])
    r = ro.rank
    F = (r2 / r) / ((1 - r2) / (T - r - 1))
    rej = stats.f.sf(F, r, T - r - 1) < 0.05
    pred = ro.predict(Xte, b, my)
    ratio = ((y[:, T:] - pred) ** 2).mean(1) / ((y[:, T:] - my) ** 2).mean(1)
    return r2, rej, ratio


def summary(r2, rej, ratio, rank, mask):
    return {"reps": int(mask.sum()), "rank": float(rank[mask].mean()), "r2_median": float(np.median(r2[mask])),
            "r2_q90": float(np.quantile(r2[mask], 0.9)), "F_reject": float(rej[mask].mean()),
            "oos_mse_ratio_median": float(np.median(ratio[mask])), "oos_worse_than_mean": float((ratio[mask] > 1).mean())}


def radius_grid(T):
    return [("c=1", 1 - 1 / T), ("c=5", 1 - 5 / T), ("c=20", 1 - 20 / T), ("c=100", 1 - 100 / T), ("rho=0.9", 0.9)]


def e1():
    rows = []
    for T in (500, 2000):
        for design in ("orth_real", "orth_cplx", "single_real", "single_cplx", "gauss"):
            n_w, r_per_w = (60, 10) if design == "gauss" else (20, 25)
            for rlabel, rho in radius_grid(T):
                X, _, cls, ang, _ = states(design, rho, 2 * T, n_w=n_w, r_per_w=r_per_w)
                R = X.shape[0]
                ro = Readout(X[:, :T])
                tg = {"white": rng.standard_normal((R, 2 * T)), "ar95": ar_target(R, 2 * T, 0.95),
                      "rw": unit_root_target(2 * T, np.zeros(R))}
                if not np.allclose(ang, 0.0):
                    tg["resonant"] = unit_root_target(2 * T, ang)
                for name, y in tg.items():
                    r2, rej, ratio = evaluate(ro, X[:, T:], y, T)
                    for c in np.unique(cls):
                        m = cls == c
                        rows.append({"T": T, "design": design, "radius": rlabel, "lead": str(c), "target": name,
                                     **summary(r2, rej, ratio, ro.rank, m)})
                last = [r for r in rows if r["T"] == T and r["design"] == design and r["radius"] == rlabel]
                log(f"E1 T={T} {design} {rlabel}: " + "; ".join(
                    f"{r['lead']}/{r['target']} R2 {r['r2_median']:.3f} rej {r['F_reject']:.2f}" for r in last if r["target"] in ("rw", "resonant")))
    OUT["E1"] = rows


def e2():
    rows = []
    for T in (500, 2000):
        for design in ("single_cplx", "orth_cplx"):
            for c in (1, 5):
                X, _, cls, ang, _ = states(design, 1 - c / T, 2 * T)
                ro = Readout(X[:, :T])
                for delta in (0, 1, 3, 10, 30, 100):
                    y = unit_root_target(2 * T, ang + delta / T)
                    r2, rej, ratio = evaluate(ro, X[:, T:], y, T)
                    rows.append({"T": T, "design": design, "c": c, "delta": delta,
                                 **summary(r2, rej, ratio, ro.rank, np.ones(len(r2), bool))})
                log(f"E2 T={T} {design} c={c}: " + " ".join(f"d={r['delta']}:{r['r2_median']:.3f}" for r in rows[-6:]))
    OUT["E2"] = rows


def e3():
    rows = []
    for design in ("single_real", "orth_real"):
        for c in (1, 5):
            for T in (500, 2000, 8000):
                for label, nonlin, s in (("linear", False, 1.0), ("tanh s=0.1", True, 0.1), ("tanh s=1", True, 1.0)):
                    X, _, cls, ang, q1 = states(design, 1 - c / T, 2 * T, nonlin=nonlin, in_scale=s)
                    R = X.shape[0]
                    ro = Readout(X[:, :T])
                    y = unit_root_target(2 * T, np.zeros(R))
                    r2, rej, ratio = evaluate(ro, X[:, T:], y, T)
                    z = (X[:, :T] @ q1[..., None])[..., 0]
                    z0 = z[:, :-1] - z[:, :-1].mean(1, keepdims=True)
                    z1 = z[:, 1:] - z[:, 1:].mean(1, keepdims=True)
                    rho_hat = (z0 * z1).sum(1) / (z0 ** 2).sum(1)
                    rows.append({"design": design, "c": c, "T": T, "unit": label,
                                 **summary(r2, rej, ratio, ro.rank, np.ones(R, bool)),
                                 "lead_dir_sd": float(np.median(z.std(1))), "lead_dir_eff_c": float(np.median(T * (1 - rho_hat)))})
                    log(f"E3 {design} c={c} T={T} {label}: R2 {rows[-1]['r2_median']:.3f} rej {rows[-1]['F_reject']:.2f} "
                        f"sd {rows[-1]['lead_dir_sd']:.2f} eff c {rows[-1]['lead_dir_eff_c']:.1f}")
                    del X, ro
    OUT["E3"] = rows


def e4():
    rows = []
    K = 3 * N
    for T in (500, 2000):
        for design in ("orth_cplx", "single_real", "gauss"):
            for rlabel, rho in radius_grid(T) + [("rho=0.5", 0.5)]:
                X, u, _, _, _ = states(design, rho, K + 2 * T)
                ro = Readout(X[:, K:K + T])
                Xte = X[:, K + T:]
                mc_tr = np.zeros(X.shape[0])
                mc_te = np.zeros(X.shape[0])
                for k in range(1, K + 1):
                    ytr, yte = u[:, K - k:K - k + T], u[:, K + T - k:K + 2 * T - k]
                    b, my, r2 = ro.fit(ytr)
                    mc_tr += r2
                    mc_te += 1 - ((yte - ro.predict(Xte, b, my)) ** 2).mean(1) / yte.var(1)
                rows.append({"T": T, "design": design, "radius": rlabel, "rank": float(ro.rank.mean()),
                             "mc_train": float(mc_tr.mean()), "mc_test": float(mc_te.mean()), "mc_test_sd": float(mc_te.std())})
                log(f"E4 T={T} {design} {rlabel}: rank {rows[-1]['rank']:.1f} MC train {mc_tr.mean():.2f} test {mc_te.mean():.2f}")
    OUT["E4"] = rows


if __name__ == "__main__":
    parts = sys.argv[1:] or ["E1", "E2", "E3", "E4"]
    for p in parts:
        {"E1": e1, "E2": e2, "E3": e3, "E4": e4}[p]()
    OUT["seed"] = SEED
    OUT["N"] = N
    with open(f"na_results_{''.join(parts)}.json", "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1)
    log("done")
