"""
estudo_gradiente_mq.py — gradiente por cruzamento: k-ésimo evento x mínimos quadrados (MQ)
===========================================================================================
Pergunta: com o ponto mais próximo (k = 1) o gradiente salta quando um ponto entra na
falha. Ajustar por mínimos quadrados os k primeiros cruzamentos (k = 2 a 5),
x_i = |t|_(i) = |g/g'|_(i),  y_i = i/N, deixa o gradiente mais estável e melhora a otimização?

Estimadores (sps_rbdo.crossing_gradient). "Entrando" = side='safe': só pontos seguros, que
entram na falha a |t| = |g/g'| (os pontos "até a falha"); "dois lados" = side='both'.
    original            k = 1, side='forward':  (1/N)/dx_min
    MQ k                estimator='ls': ajuste pela origem nos k primeiros eventos / ls_bias(k)
    k-ésimo k           estimator='kth': (k-1)/(c·N·|t|_(k)), c = 2 nos dois lados
    padrão              k-ésimo, k auto (0,15·nf, 8 a 30), dois lados

A) Viés e dispersão num ponto fixo: R - S, beta = 3, 300 amostras, N = 1e4 e 1e5.
B) Continuidade no modelo de camadas fixas (o que o SLP interno enxerga): muS -> muS + Δ,
   uma amostra (N = 1e5), Δ de 0 até a validade do modelo (metade dos pontos seguros
   avaliados cruzou, cross_frac = 0,5); figura estudo_gradiente_mq.png.
C) Otimização, 10 sementes por estimador (N = 1e5): SPS-RBDO no R - S, no benchmark de
   3 restrições e no caso só-g1 (ótimo em fronteira curva); SPS-RO no exemplo 2 de
   Carlon et al. (2022).
"""
import time
import warnings

import numpy as np
import scipy.stats as st
from scipy import special

from sps_rbdo import RandomVariable, Constraint, SPSRBDO, sps, crossing_gradient, ls_bias
from ro_sps import SPSRO
from validacao_sps import make_bench, beta_mc, G1, G2
from validacao_ro_carlon import EX2, make_mc

warnings.simplefilter("ignore", UserWarning)
SQ2 = np.sqrt(2.0)
MU_S = 3.0
MU_R = MU_S + 3.0 * SQ2                     # beta = 3
RV_RS = [(st.norm(MU_R, 1.0), "capacity"), (st.norm(MU_S, 1.0), "load")]
g_rs = lambda X: X[:, 0] - X[:, 1]
dpf_an = lambda D: np.exp(-0.5 * ((MU_R - MU_S - D) / SQ2) ** 2) / np.sqrt(2 * np.pi) / SQ2   # dPf/dmuS

CONF = [("original: k=1, forward", 1, "forward", "kth"),
        ("MQ k=2, entrando", 2, "safe", "ls"),
        ("MQ k=3, entrando", 3, "safe", "ls"),
        ("MQ k=5, entrando", 5, "safe", "ls"),
        ("k-ésimo k=5, entrando", 5, "safe", "kth"),
        ("MQ k=5, dois lados", 5, "both", "ls"),
        ("k-ésimo k=5, dois lados", 5, "both", "kth"),
        ("padrão: k-ésimo k auto, 2 lados", "auto", "both", "kth")]


def br(x, nd=1):
    return f"{x:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")


# ---------------------------------------------------------------------------------------
def part_a():
    print("A) VIÉS E DISPERSÃO NUM PONTO FIXO — R - S, beta = 3; razão estimado/analítico de dPf/dmuS\n")
    rows = (CONF[:1] + [("MQ k=2, entrando, sem correção", 2, "safe", "raw"),
                        ("MQ k=5, entrando, sem correção", 5, "safe", "raw")] + CONF[1:])
    for N in (10 ** 4, 10 ** 5):
        res = {c[0]: [] for c in rows}
        for s in range(300):
            r = sps(g_rs, N, RV_RS, seed=1000 + s)
            G = r.g[r.grad_rows]
            for nm, k, side, est in rows:
                gr, info = crossing_gradient(G, r.J, N, k, side, "ls" if est == "raw" else est, nf=r.nf)
                v = gr[1] * (ls_bias(info[1]["k_used"]) if est == "raw" else 1.0)
                res[nm].append(v / dpf_an(0.0))
        print(f"N = {N:.0e} (nf médio ≈ {N * special.ndtr(-3):.0f}), 300 amostras")
        print(f"{'estimador':>34} {'média':>7} {'mediana':>8} {'CoV':>6} {'P5':>6} {'P95':>6}")
        for nm, *_ in rows:
            x = np.array(res[nm])
            print(f"{nm:>34} {x.mean():7.3f} {np.median(x):8.3f} {x.std() / x.mean():6.3f} "
                  f"{np.percentile(x, 5):6.2f} {np.percentile(x, 95):6.2f}")
        print()
    print("Poisson de taxa 1 (k primeiros eventos), fator de viés do MQ pela origem sem correção:")
    print("   " + "   ".join(f"k={k}: {ls_bias(k):.3f}" for k in (2, 3, 4, 5, 8, 10, 20)))


# ---------------------------------------------------------------------------------------
def part_b(fig_path="estudo_gradiente_mq.png"):
    print("\n\nB) CONTINUIDADE NO MODELO DE CAMADAS FIXAS — muS -> muS + Δ (R - S, N = 1e5, uma amostra)\n")
    N = 100_000
    r = sps(g_rs, N, RV_RS, seed=2026)
    G, J = r.g[r.grad_rows], r.J[:, 1:2]                     # dg/dmuS (= -1)
    safe = G > 0
    t_safe = np.sort(G[safe] / -J[safe, 0])
    d_max = 0.999 * t_safe[safe.sum() // 2]                  # limite de validade (cross_frac = 0,5)
    D = np.linspace(0.0, d_max, 3001)
    nfD = np.array([np.count_nonzero(G + J[:, 0] * x <= 0) for x in D])
    ratio = {}
    for nm, k, side, est in CONF:
        v = np.array([crossing_gradient(G + J[:, 0] * x, J, N, k, side, est, nf=int(n))[0][0]
                      for x, n in zip(D, nfD)])
        ratio[nm] = v / dpf_an(D)
    print(f"pontos avaliados no SPS: {G.size} ({int(safe.sum())} seguros);  Δ de 0 a {br(d_max, 4)};  "
          f"nf: {nfD[0]} -> {nfD[-1]} ({nfD[-1] - nfD[0]} pontos entram na falha);  grade de {D.size} valores")
    print(f"{'estimador':>34} {'média':>7} {'RMS(r-1)':>9} {'máx':>8} {'maior salto':>12} {'variação total':>15}")
    for nm, *_ in CONF:
        x = ratio[nm]
        dx = np.abs(np.diff(x))
        print(f"{nm:>34} {x.mean():7.3f} {np.sqrt(np.mean((x - 1) ** 2)):9.3f} {x.max():8.2f} "
              f"{dx.max():12.3f} {dx.sum():15.2f}")
    print("r = estimado/analítico ao longo do caminho; salto = |r(Δ_j+1) - r(Δ_j)| na grade;")
    print("variação total = soma dos saltos (gradiente suave ≈ |r(fim) - r(início)|).")
    _figure(D, nfD, ratio, fig_path)


def _figure(D, nfD, ratio, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    show = [("original: k=1, forward", "k = 1 (ponto mais próximo)", "#257de0"),
            ("MQ k=5, entrando", "MQ, 5 pontos entrando na falha", "#f47230"),
            ("MQ k=5, dois lados", "MQ, 5 pontos, dois lados", "#00b894"),
            ("padrão: k-ésimo k auto, 2 lados", "k-ésimo, k auto, dois lados (padrão)", "#f2a600")]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": ink2,
                         "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2})
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=200)
    top = 12.0
    for key, lab, col in show:
        y = np.clip(ratio[key], 1e-3, top)
        ax.plot(D, y, color=col, lw=1.4, label=lab, solid_joinstyle="round")
    ax.axhline(1.0, color=ink, lw=0.9, ls=(0, (4, 3)), label="analítico")
    cross = D[1:][np.diff(nfD) > 0]
    ax.vlines(cross, 0.2, 0.235, color=ink2, lw=0.7)
    ax.set_yscale("log")
    ax.set_ylim(0.2, top * 1.05)
    ax.set_yticks([0.25, 0.5, 1, 2, 4, 8])
    ax.set_yticklabels(["0,25", "0,5", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlim(D[0], D[-1])
    xt = np.arange(0, D[-1] + 1e-9, 0.01)
    ax.set_xticks(xt)
    ax.set_xticklabels([br(v, 2) for v in xt])
    ax.grid(axis="y", color=grid, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("deslocamento Δ da média de S")
    ax.set_ylabel("dPf/dμS estimado / analítico")
    fig.suptitle("Gradiente ao longo de μS → μS + Δ no modelo de camadas fixas\n"
                 "R − S, β = 3, N = 1e5, uma amostra; Δ até a validade do modelo (cross_frac = 0,5)",
                 x=0.02, ha="left", fontsize=9.2, color=ink, linespacing=1.4)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.02, 0.885), ncol=2,
               fontsize=7.6, frameon=False, labelcolor=ink, columnspacing=1.6, handlelength=2.2)
    fig.text(0.02, 0.015, f"Tracinhos no pé: Δ em que um ponto entra na falha ({len(cross)} no caminho).\n"
             f"k = 1 cortado em {top:.0f}× (tende a infinito quando o ponto mais próximo chega a g = 0).",
             fontsize=7.4, color=ink2, va="bottom", linespacing=1.4)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.74, bottom=0.2)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"figura: {path}")


# ---------------------------------------------------------------------------------------
OPT = [("original: k=1, forward", dict(k=1, side="forward")),
       ("MQ k=2, entrando", dict(k=2, side="safe", estimator="ls")),
       ("MQ k=5, entrando", dict(k=5, side="safe", estimator="ls")),
       ("k-ésimo k=5, entrando", dict(k=5, side="safe")),
       ("MQ k=5, dois lados", dict(k=5, side="both", estimator="ls")),
       ("k-ésimo k=5, dois lados", dict(k=5, side="both")),
       ("padrão: k-ésimo k auto, 2 lados", dict())]
SEEDS = range(10)


def _hdr(extra):
    print(f"{'estimador':>34} {extra} {'convergiu':>9} {'ciclos':>7} {'chamadas':>9}")


def part_c():
    print("\n\nC) OTIMIZAÇÃO — 10 sementes por estimador, N = 1e5\n")

    print("C1) RBDO R - S: min muR s.a. beta >= 3 (analítico muR* = 7,2426);  beta verdadeiro no ótimo")
    _hdr(f"{'erro médio':>10} {'dp':>7} {'máx |erro|':>10} {'beta mín':>9}")
    rvs = [RandomVariable("normal", std=1.0, mean_dv=0), RandomVariable("normal", mean=MU_S, std=1.0)]
    con = [Constraint(lambda X, d: X[:, 0] - X[:, 1], beta_t=3.0)]
    for nm, kw in OPT:
        out = [SPSRBDO(lambda d: d[0], rvs, con, bounds=[(3, 15)], N=100_000, seed=s, verbose=False,
                       **kw).run([10.0]) for s in SEEDS]
        e = np.array([o.d[0] - MU_R for o in out])
        b = (np.array([o.d[0] for o in out]) - MU_S) / SQ2
        print(f"{nm:>34} {e.mean():+10.4f} {e.std():7.4f} {np.abs(e).max():10.4f} {b.min():9.3f} "
              f"{sum(o.converged for o in out):>6}/10 {np.mean([o.cycles for o in out]):7.1f} "
              f"{np.mean([o.n_calls.sum() for o in out]):9.0f}")

    Uind = np.random.default_rng(999).standard_normal((4_000_000, 2))
    print("\nC2) Benchmark, 3 restrições (MC exato: d* = (3,4541; 3,2765), f* = 6,7306);  beta por MC independente (4e6)")
    _hdr(f"{'f* médio':>9} {'dp':>7} {'máx |f-fMC|':>11} {'beta mín':>9}")
    for nm, kw in OPT:
        out = [make_bench(0.3, 3.0, 100_000, s, **kw).run([5.0, 5.0]) for s in SEEDS]
        f = np.array([o.f for o in out])
        bmin = min(min(beta_mc(G1, o.d, 0.3, Uind)[0], beta_mc(G2, o.d, 0.3, Uind)[0]) for o in out)
        print(f"{nm:>34} {f.mean():9.4f} {f.std():7.4f} {np.abs(f - 6.7306).max():11.4f} {bmin:9.3f} "
              f"{sum(o.converged for o in out):>6}/10 {np.mean([o.cycles for o in out]):7.1f} "
              f"{np.mean([o.n_calls.sum() for o in out]):9.0f}")

    print("\nC3) Só g1 — ótimo em fronteira curva (MC exato: d* = (4,0485; 2,3802), f* = 6,4287)")
    _hdr(f"{'f* médio':>9} {'dp':>7} {'d1 médio':>9} {'dp d1':>7}")
    rv1 = [RandomVariable("normal", std=0.3, mean_dv=0), RandomVariable("normal", std=0.3, mean_dv=1)]
    for nm, kw in OPT:
        out = [SPSRBDO(lambda d: d.sum(), rv1, [Constraint(lambda X, d: G1(X), 3.0)], bounds=[(0, 10)] * 2,
                       N=100_000, seed=s, grad_f=lambda d: np.ones(2), verbose=False, **kw).run([5.0, 5.0])
               for s in SEEDS]
        f = np.array([o.f for o in out])
        d1 = np.array([o.d[0] for o in out])
        print(f"{nm:>34} {f.mean():9.4f} {f.std():7.4f} {d1.mean():9.4f} {d1.std():7.4f} "
              f"{sum(o.converged for o in out):>6}/10 {np.mean([o.cycles for o in out]):7.1f} "
              f"{np.mean([o.n_calls.sum() for o in out]):9.0f}")
    del Uind

    print("\nC4) Otimização de risco — Carlon et al. (2022), exemplo 2;  f em amostra independente (4e6)")
    ind = make_mc(EX2, 4_000_000, 999)
    f_ref = ind((1.9332, 12.9986))[0]
    print(f"    referência MC (N = 2e6, Nelder-Mead): d* = (1,9332; 12,9986), f = {f_ref:.4f}")
    _hdr(f"{'erro médio':>10} {'máx erro':>9} {'b* médio':>9} {'h* médio':>9}")
    for nm, kw in OPT:
        out = [SPSRO(EX2["C0"], EX2["costs"], EX2["rvs"], EX2["modes"], EX2["bounds"], N=100_000, seed=s,
                     **kw).run(EX2["starts"][0]) for s in SEEDS]
        e = np.array([(ind(o.d)[0] - f_ref) / f_ref for o in out])
        D = np.array([o.d for o in out])
        print(f"{nm:>34} {e.mean():+10.2%} {e.max():+9.2%} {D[:, 0].mean():9.4f} {D[:, 1].mean():9.4f} "
              f"{sum(o.converged for o in out):>6}/10 {np.mean([o.cycles for o in out]):7.1f} "
              f"{np.mean([o.n_calls.sum() for o in out]):9.0f}")


def main():
    t0 = time.time()
    part_a()
    part_b()
    part_c()
    print(f"\ntempo total: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
