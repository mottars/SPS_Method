"""
comparacao_rbdo.py — SPS-RBDO x SAA com função escore x buffered failure probability
=====================================================================================
Mesmo N, mesma amostra base (sementes iguais), mesmo laço externo (SLP + região de
confiança). Só muda o estimador de Pf e de seu gradiente.

1. Gradiente dPf/dμ em R - S (beta = 3): cruzamento (SPS) x função escore, 300 repetições.
2. RBDO R - S: ótimos analíticos.
3. RBDO benchmark de 3 restrições (Youn, Choi e Du, 2005; sigma = 0.3, beta_t = 3).
   beta conferido por Monte Carlo independente (N = 4e6).
"""
import time
import warnings

import numpy as np
import scipy.stats as st
from scipy import special

from sps_rbdo import RandomVariable, Constraint, SPSRBDO, sps, crossing_gradient
from rbdo_simulacao import SimRBDO, score_wrt_mean

warnings.simplefilter("ignore", UserWarning)
LINE = "=" * 84
N = 100_000
SEEDS = range(5)


def run(method, f, rvs, cons, bounds, d0, seed, grad_f=None, N=N):
    t = time.time()
    if method == "sps":
        r = SPSRBDO(f, rvs, cons, bounds, N=N, seed=seed, grad_f=grad_f, verbose=False).run(d0)
    else:
        r = SimRBDO(f, rvs, cons, bounds, N=N, seed=seed, method=method, grad_f=grad_f).run(d0)
    return r, time.time() - t


NAMES = {"sps": "SPS-RBDO (camadas fixas)", "score": "SAA + função escore", "buffered": "buffered Pf (bPf <= Pf_alvo)"}


def main():
    t0 = time.time()

    # -------------------------------------------------------------------------------
    print(LINE + "\n1) GRADIENTE dPf/dmuS em R - S (beta = 3), 300 repetições: razão estimado/exato\n" + LINE)
    muR = 3.0 + 3.0 * np.sqrt(2.0)
    an = np.exp(-4.5) / np.sqrt(2 * np.pi) / np.sqrt(2.0)
    rvS = RandomVariable("normal", mean=3.0, std=1.0, mean_dv=0)
    for n in (10 ** 4, 10 ** 5):
        cr, sc, calls_cr = [], [], []
        for s in range(300):
            r = sps(lambda X: X[:, 0] - X[:, 1], n, [(st.norm(muR, 1), "capacity"), (st.norm(3, 1), "load")],
                    seed=1000 + s)
            cr.append(crossing_gradient(r.g[r.grad_rows], r.J, n)[0][1] / an)
            calls_cr.append(r.n_calls)
            fail = (r.X[:, 0] - r.X[:, 1]) <= 0                         # MC bruto: n chamadas
            sc.append(score_wrt_mean(rvS, r.U[fail, 1], [3.0]).sum() / n / an)
        for nm, x, c in (("cruzamento (SPS)", cr, np.mean(calls_cr)), ("função escore (MC)", sc, n)):
            x = np.array(x)
            print(f"N = {n:>6}  {nm:>20}: média {x.mean():.3f}  CoV {x.std() / x.mean():.3f}  "
                  f"chamadas de g ≈ {c:,.0f}".replace(",", "."))

    # -------------------------------------------------------------------------------
    print("\n" + LINE + "\n2) RBDO R - S: min muR  s.a. confiabilidade >= alvo (beta_t = 3)\n" + LINE)
    p = special.ndtr(-3.0)
    z = special.ndtri(1 - p)
    kb = np.exp(-z * z / 2) / np.sqrt(2 * np.pi) / p
    ref = {"sps": 3 + 3 * np.sqrt(2), "score": 3 + 3 * np.sqrt(2), "buffered": 3 + kb * np.sqrt(2)}
    rvs = [RandomVariable("normal", std=1.0, mean_dv=0), RandomVariable("normal", mean=3.0, std=1.0)]
    con = [Constraint(lambda X, d: X[:, 0] - X[:, 1], beta_t=3.0)]
    print(f"{'método':>30} {'muR* (média ± dp)':>20} {'analítico':>10} {'ciclos':>7} {'chamadas de g':>14}")
    for m in ("sps", "score", "buffered"):
        rs = [run(m, lambda d: d[0], rvs, con, [(3, 15)], [10.0], s)[0] for s in SEEDS]
        D = np.array([r.d[0] for r in rs])
        print(f"{NAMES[m]:>30} {D.mean():>11.4f} ± {D.std():.4f} {ref[m]:>10.4f} "
              f"{np.mean([r.cycles for r in rs]):>7.1f} {np.mean([r.n_calls.sum() for r in rs]):>14,.0f}".replace(",", "."))
    print(f"   (buffered: bPf <= Phi(-3) equivale a beta real = {kb:.4f}; é mais conservador por construção)")

    # -------------------------------------------------------------------------------
    print("\n" + LINE + "\n3) RBDO benchmark de 3 restrições: min d1 + d2, X_i ~ N(d_i, 0.3), beta_t = 3, d0 = (5, 5)\n" + LINE)
    G = [lambda X: X[:, 0] ** 2 * X[:, 1] / 20 - 1,
         lambda X: (X[:, 0] + X[:, 1] - 5) ** 2 / 30 + (X[:, 0] - X[:, 1] - 12) ** 2 / 120 - 1,
         lambda X: 80 / (X[:, 0] ** 2 + 8 * X[:, 1] + 5) - 1]
    rvs = [RandomVariable("normal", std=0.3, mean_dv=0), RandomVariable("normal", std=0.3, mean_dv=1)]
    cons = [Constraint(lambda X, d, g=g: g(X), 3.0) for g in G]
    Uind = np.random.default_rng(999).standard_normal((4_000_000, 2))

    def beta_ind(d):
        X = d + 0.3 * Uind
        return [-special.ndtri(np.mean(g(X) <= 0)) for g in G[:2]]

    print("Referência: ótimo por MC exato (N = 4e6) f* = 6.7306;  FORM/PMA+ f* = 6.7257\n")
    print(f"{'método':>30} {'f* (média ± dp)':>18} {'beta1 real':>11} {'beta2 real':>11} {'convergiu':>10} "
          f"{'ciclos':>7} {'chamadas de g':>14} {'tempo':>7}")
    for m in ("sps", "score", "buffered"):
        rs, ts = [], []
        for s in SEEDS:
            r, t = run(m, lambda d: d[0] + d[1], rvs, cons, [(0, 10), (0, 10)], [5.0, 5.0], s,
                       grad_f=lambda d: np.ones(2))
            rs.append(r); ts.append(t)
        F = np.array([r.f for r in rs])
        B = np.array([beta_ind(r.d) for r in rs])
        print(f"{NAMES[m]:>30} {F.mean():>9.4f} ± {F.std():.4f} {B[:, 0].mean():>11.3f} {B[:, 1].mean():>11.3f} "
              f"{sum(r.converged for r in rs):>7}/{len(rs)} {np.mean([r.cycles for r in rs]):>7.1f} "
              f"{np.mean([r.n_calls.sum() for r in rs]):>14,.0f} {np.mean(ts):>6.1f}s".replace(",", "."))
    print("   (buffered: beta real esperado ≈ 3.28 em cada restrição ativa, por construção)")
    print(f"\ntempo total: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
