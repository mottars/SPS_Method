"""
estudo_carga_ex3.py — modelo da carga no exemplo 3 de Carlon et al. (2022)
==========================================================================
Viga corroída: S(τ) = F(τ)·L/4 + ρ·b0·h0·L²/8,  R(τ) = (b - 2κτ)(h - 2κτ)²·fy/4,  τ em [0, 10] anos.
F(τ): processo gaussiano estacionário, média 200 kN, CoV 0,3, comprimento de correlação λ = 1 mês.
Autocorrelação assumida: ρ(Δτ) = exp(-(Δτ/λ)²) (forma do exemplo 1 do artigo; o exemplo 3 não a dá).

Três modelos de carga, com as mesmas amostras de fy, b e h (números aleatórios comuns):
  A. processo: 120 instantes mensais, falha se max_k S(τ_k)/R(τ_k) > 1
  B. VA média no tempo: F̄ = (1/n) Σ F(τ_k), gaussiana com média 200 e
     Var(F̄) = σ²/n² · Σ_i Σ_j ρ(|τ_i - τ_j|)   (exata para processo gaussiano)
  C. VA com a dispersão original: F ~ N(200, 60) fixa no tempo
  D. VA do máximo no tempo: F_max = max_k F(τ_k), distribuição empírica tirada do processo
Nos modelos B, C e D a carga é constante e R decresce, então a falha é avaliada em τ = 10 anos.
Ao final, testa outras hipóteses de processo (λ, discretização, forma da autocorrelação)
contra a Pf implícita no custo publicado no ótimo do artigo.
"""
import time

import numpy as np
from scipy import optimize, special

MU_F, SD_F, LAM = 200.0, 60.0, 1.0 / 12.0          # kN, kN, anos
KAPPA, LB, RHO, TF = 1e-3, 5.0, 78.5, 10.0
TAUS = np.arange(1, 121) / 12.0                     # 120 instantes mensais (anos)
N, CHUNK, SEED = 1_000_000, 100_000, 2024

RHO_M = np.exp(-((TAUS[:, None] - TAUS[None, :]) / LAM) ** 2)
w, V = np.linalg.eigh(RHO_M)
A = V * np.sqrt(np.clip(w, 0.0, None))              # F = μ + σ·A·ξ,  ξ ~ N(0, I)
SD_MEAN = SD_F * np.sqrt(RHO_M.sum()) / TAUS.size   # desvio de F̄ (analítico)


def lognorm(m, cov, u):
    z = np.sqrt(np.log1p(cov ** 2))
    return m * np.exp(-0.5 * z * z + z * u)


def chunks():
    """Mesmas amostras em toda avaliação (sementes fixas por bloco)."""
    for c in range(N // CHUNK):
        rng = np.random.default_rng([SEED, c])
        u = rng.standard_normal((CHUNK, 4))
        xi = rng.standard_normal((CHUNK, TAUS.size))
        yield u, xi


def pf_all(d):
    """Pf dos quatro modelos no projeto d = (b0, h0)."""
    b0, h0 = d
    nf = np.zeros(4)
    for u, xi in chunks():
        fy = lognorm(240e3, 0.10, u[:, 0])
        b, h = lognorm(b0, 0.03, u[:, 1]), lognorm(h0, 0.03, u[:, 2])
        D = RHO * b0 * h0 * LB ** 2 / 8.0
        R = lambda tau: (b - 2 * KAPPA * tau) * (h - 2 * KAPPA * tau) ** 2 * fy / 4.0
        F = MU_F + SD_F * (xi @ A.T)                                    # (chunk, 120)
        Rt = (b[:, None] - 2 * KAPPA * TAUS) * (h[:, None] - 2 * KAPPA * TAUS) ** 2 * fy[:, None] / 4.0
        nf[0] += np.count_nonzero(np.any(F * LB / 4.0 + D > Rt, axis=1))          # A processo
        R10 = R(TF)
        Fbar = MU_F + SD_MEAN * u[:, 3]
        nf[1] += np.count_nonzero(Fbar * LB / 4.0 + D > R10)                     # B média
        Fva = MU_F + SD_F * u[:, 3]
        nf[2] += np.count_nonzero(Fva * LB / 4.0 + D > R10)                      # C VA original
        nf[3] += np.count_nonzero(F.max(axis=1) * LB / 4.0 + D > R10)            # D máximo
    return nf / N


def cost(d, pf):
    return 10.0 * d[0] * d[1] * LB + 10.0 * pf


NAMES = ["A. processo (120 meses)", "B. VA média no tempo", "C. VA dispersão original", "D. VA máximo no tempo"]


def main():
    t0 = time.time()
    print(f"Carga: média {MU_F} kN, desvio {SD_F} kN, λ = 1 mês, 120 instantes")
    print(f"VA média no tempo (analítico): desvio = {SD_MEAN:.2f} kN  (CoV {SD_MEAN / MU_F:.3f}, "
          f"{SD_F / SD_MEAN:.1f}× menor que o original)")
    print(f"Autocorrelação entre meses vizinhos: {np.exp(-1):.3f}; a dois meses: {np.exp(-4):.4f}\n")

    print(f"Pf e custo no ótimo publicado d = (0,2; 0,238)  [artigo: f = 2,4383 -> Pf ≈ 5,8e-3], N = {N:.0e}")
    d_pap = (0.2, 0.238)
    pfs = pf_all(d_pap)
    for nm, p in zip(NAMES, pfs):
        se = np.sqrt(p * (1 - p) / N)
        print(f"  {nm:>26}: Pf = {p:.3e} ± {se:.1e}   f = {cost(d_pap, p):.4f}")

    print("\nÓtimo de cada modelo (b0 no limite 0,2; h0 por busca escalar com amostra fixa):")
    print(f"  {'modelo':>26} {'h0*':>8} {'f*':>8} {'Pf*':>10}   f do ótimo de cada modelo avaliado no processo")
    best = {}
    for m, nm in enumerate(NAMES):
        r = optimize.minimize_scalar(lambda h0: cost((0.2, h0), pf_all((0.2, h0))[m]),
                                     bounds=(0.205, 0.32), method="bounded", options={"xatol": 2e-4})
        best[m] = r.x
    for m, nm in enumerate(NAMES):
        p = pf_all((0.2, best[m]))
        print(f"  {nm:>26} {best[m]:8.4f} {cost((0.2, best[m]), p[m]):8.4f} {p[m]:10.3e}   "
              f"f_processo = {cost((0.2, best[m]), p[0]):.4f}")
    p_up = pf_all((0.205, best[0]))[0]
    print(f"\nConferência do limite: no processo, b0 = 0,205 dá f = {cost((0.205, best[0]), p_up):.4f} "
          f"(> f* com b0 = 0,2)")
    print("\nQual processo reproduz o artigo? Pf em (0,2; 0,238) para outras hipóteses (N = 3e5):")
    for npts, lam, kind in [(120, 1 / 12, "gauss"), (120, 1 / 12, "exp"), (10, 1 / 12, "gauss"),
                            (120, 1.0, "gauss"), (120, 40 / 12, "gauss"), (120, 10.0, "gauss")]:
        print(f"  {npts:>4} instantes, λ = {lam * 12:5.0f} meses, autocorrelação {kind:>5}: "
              f"Pf = {pf_process_variant(npts, lam, kind):.3e}")
    print("  (alvo implícito no custo publicado: Pf ≈ 5,8e-3)")
    print(f"tempo: {time.time() - t0:.0f} s")


def pf_process_variant(npts, lam, kind, n=300_000, d=(0.2, 0.238)):
    """Pf do processo em d para outra discretização/autocorrelação (amostra própria)."""
    b0, h0 = d
    rng = np.random.default_rng(7)
    u = rng.standard_normal((n, 3))
    fy = lognorm(240e3, 0.10, u[:, 0])
    b, h = lognorm(b0, 0.03, u[:, 1]), lognorm(h0, 0.03, u[:, 2])
    D = RHO * b0 * h0 * LB ** 2 / 8.0
    t = np.arange(1, npts + 1) * TF / npts
    dt = np.abs(t[:, None] - t[None, :])
    Rm = np.exp(-(dt / lam) ** 2) if kind == "gauss" else np.exp(-dt / lam)
    ww, VV = np.linalg.eigh(Rm)
    Am = VV * np.sqrt(np.clip(ww, 0.0, None))
    Rt = (b[:, None] - 2 * KAPPA * t) * (h[:, None] - 2 * KAPPA * t) ** 2 * fy[:, None] / 4.0
    nf = 0
    for s in range(0, n, 50_000):
        F = MU_F + SD_F * (np.random.default_rng(s).standard_normal((50_000, npts)) @ Am.T)
        nf += np.count_nonzero(np.any(F * LB / 4.0 + D > Rt[s:s + 50_000], axis=1))
    return nf / n


if __name__ == "__main__":
    main()
