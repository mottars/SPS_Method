"""
validacao_ro_carlon.py — exemplos 2 e 3 de Carlon et al. (2022)
================================================================
Carlon, Kroetz, Torii, Lopez e Miguel. Risk optimization using the Chernoff bound and
stochastic gradient descent. Reliability Engineering & System Safety 223 (2022) 108512.

Otimização de risco (RO):  min f(d) = C0(d) + Σ C_i(d)·Pf_i(d)   (ro_sps.SPSRO).

Exemplo 2 — viga em balanço, d = (b, h) determinísticos [cm]; unidades kN e cm.
    modo 1 (colapso plástico): P·L/Mp > 1,  Mp = b·h²/4·fy
    modo 2 (flambagem lateral-torcional): P/Pcr > 1,  Pcr = 4,013·√(E·Iy·C)/L²,
        Iy = b³h/12,  C = b²·h·G/3 (como impresso no artigo),  E = 2,7273·G
    fy, G, L, P ~ normais truncadas em 0 (Tabela 2);  f = bh(1 + 2ΣPf) + 200ΣPf
    Referência do artigo (MC 1e7): d* = (1,948; 12,972), f* = 26,0419.

Exemplo 3 — viga de aço corroída, d = (b0, h0) = médias de b e h [m]; unidades kN e m.
    S = F·L/4 + ρ_st·b0·h0·L²/8,   R(τ) = (b - 2κτ)(h - 2κτ)²·fy/4,   τ_f = 10 anos
    A carga F é tomada como VARIÁVEL ALEATÓRIA fixa no tempo (N(200, 60) kN), e não como
    processo; com R decrescente, a falha em [0, 10] anos é a falha em τ = 10 anos.
    f = 10·b0·h0·L + 10·Pf,  0,2 <= b0, h0 <= 0,6 m.
    Referência do artigo (com processo, PSO + MC 1e6): d* = (0,2; 0,238), f* = 2,4383.

Para cada exemplo: SPS-RO (N = 1e5), ótimo de referência por Monte Carlo com amostra
fixa (N = 2e6, Nelder-Mead), e f de todos os projetos numa amostra independente (N = 4e6).
"""
import time
import warnings

import numpy as np
from scipy import optimize

from sps_rbdo import RandomVariable
from ro_sps import SPSRO

warnings.simplefilter("ignore", UserWarning)
LINE = "=" * 88


# ---------------------------------------------------------------------------------------
# Exemplo 2
# ---------------------------------------------------------------------------------------
EX2_RVS = [RandomVariable("truncnormal", mean=35.0, std=3.5, name="fy"),
           RandomVariable("truncnormal", mean=7700.0, std=385.0, name="G"),
           RandomVariable("truncnormal", mean=200.0, std=10.0, name="L"),
           RandomVariable("truncnormal", mean=8.0, std=1.6, name="P")]


def ex2_g1(X, d):
    b, h = d
    return 1.0 - X[:, 3] * X[:, 2] / (b * h ** 2 / 4.0 * X[:, 0])


def ex2_g2(X, d):
    b, h = d
    G = X[:, 1]
    pcr = 4.013 * np.sqrt(2.7273 * G * b ** 3 * h / 12.0 * b ** 2 * h * G / 3.0) / X[:, 2] ** 2
    return 1.0 - X[:, 3] / pcr


EX2 = dict(name="Exemplo 2 — viga em balanço", rvs=EX2_RVS, modes=[ex2_g1, ex2_g2],
           C0=lambda d: d[0] * d[1], costs=[lambda d: 2 * d[0] * d[1] + 200] * 2,
           bounds=[(0.1, 30.0), (0.1, 30.0)], starts=[(1.6608, 10.4370)],
           paper=[("Referência (artigo)", (1.948, 12.972), 26.0419),
                  ("Adam + Chernoff (artigo)", (1.950, 12.984), 26.0525),
                  ("PSO, N = 1e3 (artigo)", (1.922, 12.895), 26.084)])


# ---------------------------------------------------------------------------------------
# Exemplo 3
# ---------------------------------------------------------------------------------------
KAPPA, TAU, LB, RHO = 1e-3, 10.0, 5.0, 78.5
EX3_RVS = [RandomVariable("lognormal", mean=240e3, cov=0.10, name="fy"),
           RandomVariable("lognormal", cov=0.03, mean_dv=0, name="b"),
           RandomVariable("lognormal", cov=0.03, mean_dv=1, name="h"),
           RandomVariable("normal", mean=200.0, std=60.0, name="F")]


def ex3_g(X, d):
    fy, b, h, F = X.T
    R = (b - 2 * KAPPA * TAU) * (h - 2 * KAPPA * TAU) ** 2 * fy / 4.0
    S = F * LB / 4.0 + RHO * d[0] * d[1] * LB ** 2 / 8.0
    return 1.0 - S / R


EX3 = dict(name="Exemplo 3 — viga corroída (carga como VA fixa no tempo)", rvs=EX3_RVS, modes=[ex3_g],
           C0=lambda d: 10.0 * d[0] * d[1] * LB, costs=[lambda d: 10.0],
           bounds=[(0.2, 0.6), (0.2, 0.6)], starts=[(0.2, 0.2), (0.25, 0.6), (0.4, 0.5), (0.5, 0.3)],
           paper=[("Referência (artigo, processo)", (0.2, 0.238), 2.4383),
                  ("Adam, início (0,2; 0,2) (artigo)", (0.2, 0.242), 2.453)])


# ---------------------------------------------------------------------------------------
# Monte Carlo: f numa amostra fixa
# ---------------------------------------------------------------------------------------
def make_mc(ex, N, seed):
    U = np.random.default_rng(seed).standard_normal((N, len(ex["rvs"])))

    def parts(d):
        d = np.asarray(d, float)
        X = np.column_stack([rv.from_u(U[:, q], d) for q, rv in enumerate(ex["rvs"])])
        I = np.column_stack([g(X, d) <= 0.0 for g in ex["modes"]]).astype(float)
        Cs = np.array([C(d) for C in ex["costs"]])
        loss = ex["C0"](d) + I @ Cs                        # f por amostra
        return loss.mean(), loss.std(ddof=1) / np.sqrt(N), I.mean(axis=0)
    return parts


def mc_reference(ex, x0, N=2_000_000, seed=12345):
    parts = make_mc(ex, N, seed)
    r = optimize.minimize(lambda d: parts(d)[0], x0, method="Nelder-Mead", bounds=ex["bounds"],
                          options={"xatol": 1e-4, "fatol": 1e-6, "maxfev": 600})
    return r.x, r.nfev


def main():
    t_all = time.time()
    for ex in (EX2, EX3):
        print(LINE + f"\n{ex['name']}\n" + LINE)
        ind = make_mc(ex, 4_000_000, 999)

        def row(label, d, extra=""):
            f, se, pf = ind(d)
            pfs = "  ".join(f"{p:.2e}" for p in pf)
            print(f"{label:>34} ({d[0]:.4f}; {d[1]:7.4f}) {f:9.4f} ± {se:.4f}   Pf = {pfs}  {extra}")

        # --- SPS-RO ------------------------------------------------------------------
        runs = []
        for s0 in ex["starts"]:
            for seed in range(3):
                t = time.time()
                ro = SPSRO(ex["C0"], ex["costs"], ex["rvs"], ex["modes"], ex["bounds"], N=100_000, seed=seed)
                r = ro.run(s0)
                runs.append((s0, seed, r, time.time() - t))
        # --- referência MC -----------------------------------------------------------
        t = time.time()
        best = min(runs, key=lambda x: x[2].f)[2]
        d_ref, nfev = mc_reference(ex, best.d)
        t_ref = time.time() - t

        print(f"f avaliada numa amostra independente (N = 4e6); ± = erro padrão de Monte Carlo\n")
        print(f"{'projeto':>34} {'d':>18} {'f':>9}            Pf por modo")
        for label, d, f_paper in ex["paper"]:
            row(label, d, f"(f no artigo: {f_paper})")
        row("Referência MC (N = 2e6, NM)", d_ref, f"{nfev} avaliações × 2e6 = {nfev * 2e6 / 1e6:.0f}·10⁶ chamadas por modo")
        for s0, seed, r, dt in runs:
            if seed == 0:
                row(f"SPS-RO início ({s0[0]}; {s0[1]})", r.d,
                    f"{int(r.n_calls.sum())} chamadas, {r.cycles} ciclos, {dt:.1f} s")
        D = np.array([r.d for _, _, r, _ in runs])
        F = np.array([ind(r.d)[0] for _, _, r, _ in runs])
        C = np.array([r.n_calls.sum() for _, _, r, _ in runs])
        f_ref = ind(d_ref)[0]
        print(f"\nSPS-RO, {len(runs)} execuções ({len(ex['starts'])} inícios × 3 sementes, N = 1e5):")
        print(f"   d* = ({D[:, 0].mean():.4f} ± {D[:, 0].std():.4f}; {D[:, 1].mean():.4f} ± {D[:, 1].std():.4f})"
              f"   f = {F.mean():.4f} ± {F.std():.4f}   erro relativo a f_ref: {100 * (F.mean() - f_ref) / f_ref:+.2f}% "
              f"(máx {100 * (F.max() - f_ref) / f_ref:+.2f}%)")
        br = lambda x: f"{x:,.0f}".replace(",", ".")
        print(f"   chamadas de g: média {br(C.mean())} (mín {br(C.min())}, máx {br(C.max())});"
              + f" convergiu: {sum(r.converged for _, _, r, _ in runs)}/{len(runs)};  referência MC em {t_ref:.0f} s\n")
        if ex is EX2:
            F6, C6 = [], []
            for seed in range(3):
                r = SPSRO(ex["C0"], ex["costs"], ex["rvs"], ex["modes"], ex["bounds"], N=1_000_000,
                          seed=seed, nf_target=2000).run(ex["starts"][0])
                F6.append(ind(r.d)[0]); C6.append(r.n_calls.sum())
            F6 = np.array(F6)
            print(f"SPS-RO com N = 1e6 (3 sementes): erro relativo a f_ref {100 * (F6.mean() - f_ref) / f_ref:+.3f}% "
                  f"(máx {100 * (F6.max() - f_ref) / f_ref:+.3f}%), chamadas de g: média {br(np.mean(C6))}"
                  + "\n   (artigo, Adam + Chernoff: 1e6 avaliações de gradiente + 1,02e5 avaliações de g; erro 0,04%)\n")
    print(f"tempo total: {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()
