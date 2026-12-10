"""
teste_sps_tempo.py — SPS por instante no exemplo 3 de Carlon et al. (2022) com a carga como processo
====================================================================================================
Processo: F(τ) gaussiano, média 200 kN, desvio 60 kN, autocorrelação exp(-(Δτ/λ)²), λ = 1 mês,
120 instantes mensais. g(τ_k) = 1 - S(τ_k)/R(τ_k).
1. Pf acumulada: SPS por instante x Monte Carlo bruto na MESMA amostra (nf deve ser igual).
2. dPf/d(b0, h0): só pontos seguros x diferença central por MC com amostra fixa (N = 1e6),
   com o estimador do k-ésimo cruzamento (k automático = 30 e k = 8) e com mínimos quadrados
   nos 5 primeiros cruzamentos (estimator='ls'); as mesmas derivadas dg/dd servem aos três.
Obs.: ~2 min por SPS de N = 1e5 (120 instantes) em Python puro.
"""
import time

import numpy as np

from sps_tempo import sps_time, time_gradient

MU_F, SD_F, LAM = 200.0, 60.0, 1.0 / 12.0
GRADS = (("k-ésimo, k auto", "auto", "kth"), ("k-ésimo, k = 8", 8, "kth"), ("MQ, k = 5", 5, "ls"))
KAPPA, LB, RHO = 1e-3, 5.0, 78.5
TAUS = np.arange(1, 121) / 12.0
RM = np.exp(-((TAUS[:, None] - TAUS[None, :]) / LAM) ** 2)
w, V = np.linalg.eigh(RM)
A = V * np.sqrt(np.clip(w, 0.0, None))


def ln(m, cov, u):
    z = np.sqrt(np.log1p(cov ** 2))
    return m * np.exp(-0.5 * z * z + z * u)


def sample(N, seed):
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((N, 3))                       # fy, b, h
    F = np.empty((N, TAUS.size))
    for s in range(0, N, 100_000):
        F[s:s + 100_000] = MU_F + SD_F * (rng.standard_normal((min(100_000, N - s), TAUS.size)) @ A.T)
    return U, F


def g_fun(U, F, d, idx, k):
    b0, h0 = d
    fy, b, h = ln(240e3, .1, U[idx, 0]), ln(b0, .03, U[idx, 1]), ln(h0, .03, U[idx, 2])
    tau = TAUS[k]
    R = (b - 2 * KAPPA * tau) * (h - 2 * KAPPA * tau) ** 2 * fy / 4
    S = F[idx, k] * LB / 4 + RHO * b0 * h0 * LB ** 2 / 8
    return 1 - S / R


def pf_mc(U, F, d):
    b0, h0 = d
    fy, b, h = ln(240e3, .1, U[:, 0]), ln(b0, .03, U[:, 1]), ln(h0, .03, U[:, 2])
    nf = 0
    for s in range(0, len(U), 100_000):
        sl = slice(s, s + 100_000)
        Rt = (b[sl, None] - 2 * KAPPA * TAUS) * (h[sl, None] - 2 * KAPPA * TAUS) ** 2 * fy[sl, None] / 4
        nf += np.count_nonzero(np.any(F[sl] * LB / 4 + RHO * b0 * h0 * LB ** 2 / 8 > Rt, axis=1))
    return nf


def run(N, d, seed, grad=True):
    U, F = sample(N, seed)
    calls = [0]

    def g_at(idx, k):
        calls[0] += idx.size
        return g_fun(U, F, d, idx, k)

    t = time.time()
    r = sps_time(U, ["capacity"] * 3, F, "load", g_at)
    t_sps = time.time() - t
    if grad:
        memo = {}

        def jac(idx, k, g0, hh=1e-6):                 # dg/dd guardado: as 3 variantes usam o mesmo
            if k not in memo:
                J = np.empty((idx.size, 2))
                for m in range(2):
                    dd = np.array(d, float); dd[m] += hh
                    J[:, m] = (g_fun(U, F, dd, idx, k) - g0) / hh
                memo[k] = J
            return memo[k]
        r.grads = {nm: time_gradient(r, jac, k=kk, estimator=est)[0].copy() for nm, kk, est in GRADS}
    return r, U, F, t_sps


def main():
    t0 = time.time()
    d = (0.2, 0.238)
    print("1) Pf acumulada em d = (0,2; 0,238): SPS por instante x MC bruto na mesma amostra")
    print(f"{'N':>9} {'nf SPS':>8} {'nf MC':>8} {'igual':>6} {'Pf':>10} {'chamadas SPS':>13} {'chamadas MC':>12} {'redução':>8} {'tempo':>7}")
    for N in (100_000, 300_000):
        r, U, F, ts = run(N, d, seed=1, grad=False)
        nf_mc = pf_mc(U, F, d)
        print(f"{N:>9} {r.nf:>8} {nf_mc:>8} {str(r.nf == nf_mc):>6} {r.pf:10.3e} {r.n_calls:>13} "
              f"{N * TAUS.size:>12} {N * TAUS.size / r.n_calls:>7.0f}x {ts:>6.1f}s")
        del U, F
    print(f"   falhas novas por ano (N = 3e5): {np.add.reduceat(r.nf_new, np.arange(0, 120, 12)).tolist()}")

    print("\n2) dPf/d(b0, h0), só pontos seguros avaliados, 5 sementes, N = 1e5")
    rs = [run(100_000, d, seed=10 + s)[0] for s in range(5)]
    calls_g = int(np.mean([r.n_calls_grad for r in rs]))
    Uf, Ff = sample(1_000_000, 77)
    hh = np.array([0.004, 0.003])
    ref = []
    for m in range(2):
        dp, dm = np.array(d, float), np.array(d, float)
        dp[m] += hh[m]; dm[m] -= hh[m]
        ref.append((pf_mc(Uf, Ff, dp) - pf_mc(Uf, Ff, dm)) / 1e6 / (2 * hh[m]))
    for m, nm in enumerate(("b0", "h0")):
        print(f"   dPf/d{nm}   MC dif. central (N = 1e6, h = {hh[m]}): {ref[m]:8.3f}")
        for gn, _, _ in GRADS:
            G = np.array([r.grads[gn][m] for r in rs])
            print(f"   {gn:>22}: {G.mean():8.3f} ± {G.std():.3f}  (CoV {abs(G.std() / G.mean()):.2f};  "
                  f"média/ref = {G.mean() / ref[m]:.3f})")
    print(f"   chamadas extras para o gradiente: {calls_g} (2 por ponto seguro, ≤ 50 por instante)")
    print(f"\ntempo total: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
