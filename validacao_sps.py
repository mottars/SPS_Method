"""
validacao_sps.py — validação do sps_rbdo.py com exemplos da literatura
=======================================================================
1. Exatidão do SPS: nf_SPS = nf_MC na mesma amostra.
2. Gradiente por cruzamento x analítico (R-S, beta = 3): fórmula original (k=1), k-ésimo
   evento (k automático = padrão) e mínimos quadrados nos 5 primeiros cruzamentos (MQ).
3. RBDO R-S (livro-texto): ótimo analítico muR* = muS + beta_t·sqrt(sR² + sS²).
4. RBDO benchmark clássico (2 VAs, 3 restrições, sigma = 0.3, beta_t = 3, d0 = (5, 5)):
   FORM (reproduzido aqui) x MC exato (N = 4e6) x SPS-RBDO (várias sementes).
5. Limite do método: variante sigma = 0.6, beta_t = 2 (Yi et al. 2008), em que g2 deixa de
   ser monotônica na cauda da amostra.
"""
import time
import warnings

import numpy as np
import scipy.stats as st
from scipy import optimize, special

from sps_rbdo import RandomVariable, Constraint, SPSRBDO, sps, crossing_gradient

warnings.simplefilter("ignore", UserWarning)


def beta_mc(gfun, d, sig, U):
    """beta por Monte Carlo bruto (amostra U fixa) e erro padrão."""
    X = d + sig * U
    pf = np.mean(gfun(X) <= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = -special.ndtri(pf)
        se = np.sqrt(pf * (1 - pf) / len(U)) / (np.exp(-b * b / 2) / np.sqrt(2 * np.pi))
    return b, se


# Benchmark clássico ------------------------------------------------------------------
G1 = lambda X: X[:, 0] ** 2 * X[:, 1] / 20 - 1
G2 = lambda X: (X[:, 0] + X[:, 1] - 5) ** 2 / 30 + (X[:, 0] - X[:, 1] - 12) ** 2 / 120 - 1
G3 = lambda X: 80 / (X[:, 0] ** 2 + 8 * X[:, 1] + 5) - 1


def make_bench(sig, bt, N, seed, **kw):
    rvs = [RandomVariable("normal", std=sig, mean_dv=0), RandomVariable("normal", std=sig, mean_dv=1)]
    cons = [Constraint(lambda X, d: G1(X), bt, name="g1"),
            Constraint(lambda X, d: G2(X), bt, name="g2"),
            Constraint(lambda X, d: G3(X), bt, name="g3")]
    return SPSRBDO(lambda d: d[0] + d[1], rvs, cons, bounds=[(0, 10), (0, 10)], N=N, seed=seed,
                   grad_f=lambda d: np.ones(2), verbose=False, **kw)


def form_rbdo(sig, bt):
    """RBDO com FORM (RIA): beta por min ||u|| s.a. g(d + sig·u) = 0."""
    gs = [lambda x: x[0] ** 2 * x[1] / 20 - 1,
          lambda x: (x[0] + x[1] - 5) ** 2 / 30 + (x[0] - x[1] - 12) ** 2 / 120 - 1,
          lambda x: 80 / (x[0] ** 2 + 8 * x[1] + 5) - 1]

    def beta_form(gi, d):
        best = None
        for u0 in ([0.1, 0.1], [-1, -1], [1, -1], [-1, 1], [1, 1], [2, -2], [-2, 2]):
            r = optimize.minimize(lambda u: u @ u, np.array(u0, float), jac=lambda u: 2 * u,
                                  constraints=[{"type": "eq", "fun": lambda u: gi(d + sig * u)}],
                                  method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
            if r.success and abs(gi(d + sig * r.x)) < 1e-8 and (best is None or r.fun < best.fun):
                best = r
        return np.sign(gi(d)) * (np.sqrt(best.fun) if best is not None else 10.0)

    cons = [{"type": "ineq", "fun": (lambda d, i=i: beta_form(gs[i], d) - bt)} for i in range(3)]
    r = optimize.minimize(lambda d: d[0] + d[1], [5, 5], method="SLSQP", constraints=cons,
                          bounds=[(0, 10)] * 2, options={"ftol": 1e-10, "maxiter": 200})
    return r.x


def main():
    t0 = time.time()

    # ---------------------------------------------------------------------------------
    print("\n1) EXATIDÃO DO SPS: nf_SPS deve ser igual a nf_MC\n")
    muS, sR, sS = 3.0, 1.0, 1.0
    sc = np.sqrt(sR ** 2 + sS ** 2)
    muR = muS + 3.0 * sc                                          # beta = 3
    casos = [("R-S (beta=3)", lambda X: X[:, 0] - X[:, 1],
              [(st.norm(muR, sR), "capacity"), (st.norm(muS, sS), "load")])]
    dB = (3.4541, 3.2764)
    for nm, g, roles in (("g1", G1, ("capacity", "capacity")), ("g2", G2, ("load", "capacity")),
                         ("g3", G3, ("load", "load"))):
        casos.append((f"bench {nm} (sig=0.3)", g,
                      [(st.norm(dB[0], 0.3), roles[0]), (st.norm(dB[1], 0.3), roles[1])]))
    print(f"{'caso':>20} {'nf_SPS':>7} {'nf_MC':>7} {'igual':>6} {'chamadas':>9} {'N':>11} {'tempo':>7}")
    for nm, g, rv in casos:
        for N in (10 ** 5, 10 ** 6):
            t = time.time()
            r = sps(g, N, rv, seed=7, gradient=False)
            dt = time.time() - t
            nf_mc = int(np.sum(g(r.X) <= 0))
            print(f"{nm:>20} {r.nf:>7} {nf_mc:>7} {str(r.nf == nf_mc):>6} {r.n_calls:>9} "
                  f"{N:>11.0f} {dt:>6.2f}s")

    # ---------------------------------------------------------------------------------
    print("\n \n2) GRADIENTE dPf/dmu (R-S, beta = 3) x analítico\n")
    an = np.exp(-4.5) / np.sqrt(2 * np.pi) / sc
    print(f"analítico: dPf/dmuR = {-an:.5e},  dPf/dmuS = {an:.5e}")
    ests = [("original: k=1 forward", 1, "forward", "kth"), ("k=1 both", 1, "both", "kth"),
            ("MQ k=5 safe (entrando)", 5, "safe", "ls"), ("MQ k=5 both", 5, "both", "ls"),
            ("k=10 both", 10, "both", "kth"), ("k=auto both (padrão)", "auto", "both", "kth")]
    for N in (10 ** 4, 10 ** 5):
        res = {e[0]: [] for e in ests}
        for s in range(300):
            r = sps(lambda X: X[:, 0] - X[:, 1], N, [(st.norm(muR, sR), "capacity"), (st.norm(muS, sS), "load")],
                    seed=1000 + s)
            G = r.g[r.grad_rows]
            for nm, k, side, est in ests:
                gr, _ = crossing_gradient(G, r.J, N, k=k, side=side, estimator=est)
                res[nm].append(gr[1] / an)                         # dPf/dmuS (razão estimado/exato)
        print(f"\nN = {N} (nf médio ≈ {N * special.ndtr(-3):.0f});  razão estimado/exato de dPf/dmuS")
        print(f"{'estimador':>24} {'média':>8} {'mediana':>8} {'CoV':>7} {'P5':>6} {'P95':>7}")
        for nm, *_ in ests:
            x = np.array(res[nm])
            print(f"{nm:>24} {x.mean():8.3f} {np.median(x):8.3f} {x.std() / x.mean():7.3f} "
                  f"{np.percentile(x, 5):6.2f} {np.percentile(x, 95):7.2f}")

    # ---------------------------------------------------------------------------------
    print("\n \n3) RBDO R-S: min muR  s.a.  beta >= 3;  R ~ N(muR, 1), S ~ N(3, 1)\n")
    rvs = [RandomVariable("normal", std=sR, mean_dv=0), RandomVariable("normal", mean=muS, std=sS)]
    con = [Constraint(lambda X, d: X[:, 0] - X[:, 1], beta_t=3.0)]
    print(f"analítico: muR* = {muR:.4f}")
    print(f"{'semente':>8} {'muR*':>8} {'erro':>8} {'beta_SPS':>9} {'ciclos':>7} {'chamadas':>9}")
    for seed in range(5):
        opt = SPSRBDO(lambda d: d[0], rvs, con, bounds=[(3, 15)], N=100_000, seed=seed, verbose=False)
        rr = opt.run([10.0])
        print(f"{seed:>8} {rr.d[0]:8.4f} {rr.d[0] - muR:+8.4f} {rr.beta[0]:9.4f} {rr.cycles:>7} {int(rr.n_calls.sum()):>9}")

    # ---------------------------------------------------------------------------------
    print("\n \n4) RBDO BENCHMARK: min d1+d2, 3 restrições, X_i ~ N(d_i, 0.3), beta_t = 3, d0 = (5,5)\n")
    d_form = form_rbdo(0.3, 3.0)
    Uref = np.random.default_rng(12345).standard_normal((4_000_000, 2))
    Uind = np.random.default_rng(999).standard_normal((4_000_000, 2))

    def betas_ref(d, U):
        return np.array([beta_mc(G1, d, 0.3, U)[0], beta_mc(G2, d, 0.3, U)[0]])

    d_mc = d_form.copy()                       # MC exato: intersecção das curvas beta1 = beta2 = 3
    for _ in range(10):
        F = betas_ref(d_mc, Uref) - 3.0
        if np.max(np.abs(F)) < 2e-4:
            break
        Jm = np.column_stack([(betas_ref(d_mc + 0.01 * e, Uref) - betas_ref(d_mc - 0.01 * e, Uref)) / 0.02
                              for e in np.eye(2)])
        d_mc = d_mc - np.linalg.solve(Jm, F)

    def line(nm, d, extra=""):
        b1, s1 = beta_mc(G1, d, 0.3, Uind)
        b2, s2 = beta_mc(G2, d, 0.3, Uind)
        print(f"{nm:>26} ({d[0]:.4f}, {d[1]:.4f}) {d.sum():8.4f} {b1:7.3f}±{s1:.3f} {b2:7.3f}±{s2:.3f} {extra}")

    print("beta verificado com MC independente (N = 4e6)")
    print(f"{'método':>26} {'d*':>18} {'f*':>8} {'beta1':>13} {'beta2':>13} chamadas de g")
    line("FORM (RIA, reproduzido)", d_form, "-")
    line("MC exato (N=4e6)", d_mc, f"{2 * 4_000_000} por avaliação")
    runs = []
    for seed in range(10):
        opt = make_bench(0.3, 3.0, 100_000, seed)
        rr = opt.run([5.0, 5.0])
        exact = bool(np.all(opt.verify_mc(rr.d) == rr.nf))
        runs.append((rr, exact))
        if seed < 3:
            line(f"SPS-RBDO N=1e5 semente {seed}", rr.d, f"{int(rr.n_calls.sum())} ({rr.cycles} ciclos)")
    D = np.array([r.d for r, _ in runs])
    F = D.sum(axis=1)
    C = np.array([r.n_calls.sum() for r, _ in runs])
    print(f"\nSPS-RBDO, 10 sementes (N = 1e5, k auto):  d* = ({D[:, 0].mean():.4f} ± {D[:, 0].std():.4f}, "
          f"{D[:, 1].mean():.4f} ± {D[:, 1].std():.4f})   f* = {F.mean():.4f} ± {F.std():.4f}")
    print(f"   chamadas de g: média {C.mean():.0f} (mín {C.min()}, máx {C.max()});  "
          f"convergiu: {sum(r.converged for r, _ in runs)}/10;  nf_SPS = nf_MC no ótimo: "
          f"{sum(e for _, e in runs)}/10")
    opt = make_bench(0.3, 3.0, 1_000_000, 0)
    rr = opt.run([5.0, 5.0])
    line("SPS-RBDO N=1e6", rr.d, f"{int(rr.n_calls.sum())} ({rr.cycles} ciclos)")

    print("\nVariações (10 sementes, N = 1e5):")
    print(f"{'configuração':>40} {'f* médio':>9} {'dp':>7} {'convergiu':>10} {'ciclos':>7} {'chamadas':>9}")
    for nm, kw in (("k auto, both, inner linear", {}),
                   ("original k=1 forward", dict(k=1, side="forward")),
                   ("MQ k=5, entrando (side='safe')", dict(k=5, side="safe", estimator="ls")),
                   ("k auto, inner exact", dict(inner="exact")),
                   ("sem limite de validade (cross_frac=None)", dict(cross_frac=None))):
        fs, cv, cy, ca = [], 0, [], []
        for seed in range(10):
            rr = make_bench(0.3, 3.0, 100_000, seed, **kw).run([5.0, 5.0])
            fs.append(rr.f); cv += rr.converged; cy.append(rr.cycles); ca.append(rr.n_calls.sum())
        print(f"{nm:>40} {np.mean(fs):9.4f} {np.std(fs):7.4f} {cv:>7}/10 {np.mean(cy):7.1f} {np.mean(ca):9.0f}")

    print("\n4b) Só g1 (uma restrição ativa: ótimo em fronteira curva, não em vértice)")
    U1 = np.random.default_rng(5).standard_normal((2_000_000, 2))
    b1 = lambda d: beta_mc(G1, d, 0.3, U1)[0]
    d2_of = lambda d1: optimize.brentq(lambda d2: b1(np.array([d1, d2])) - 3.0, 0.5, 8.0, xtol=1e-6)
    r1 = optimize.minimize_scalar(lambda d1: d1 + d2_of(d1), bounds=(3.0, 5.5), method="bounded",
                                  options={"xatol": 1e-4})
    print(f"{'MC exato (N=2e6)':>26} ({r1.x:.4f}, {d2_of(r1.x):.4f}) {r1.fun:8.4f}")
    rvs = [RandomVariable("normal", std=0.3, mean_dv=0), RandomVariable("normal", std=0.3, mean_dv=1)]
    for seed in range(3):
        opt = SPSRBDO(lambda d: d.sum(), rvs, [Constraint(lambda X, d: G1(X), 3.0)], bounds=[(0, 10)] * 2,
                      N=100_000, seed=seed, verbose=False)
        rr = opt.run([5.0, 5.0])
        print(f"{'SPS-RBDO N=1e5 semente %d' % seed:>26} ({rr.d[0]:.4f}, {rr.d[1]:.4f}) {rr.f:8.4f}   "
              f"{int(rr.n_calls.sum())} chamadas ({rr.cycles} ciclos, convergiu = {rr.converged})")

    # ---------------------------------------------------------------------------------
    print("\n \n5) LIMITE: variante sigma = 0.6, beta_t = 2 (Yi et al. 2008), ótimo FORM (3.609, 3.659)\n")
    d6 = (3.609, 3.659)
    for N in (10 ** 5, 10 ** 6):
        r = sps(G2, N, [(st.norm(d6[0], 0.6), "load"), (st.norm(d6[1], 0.6), "capacity")], seed=2)
        nf_mc = int(np.sum(G2(r.X) <= 0))
        print(f"g2, N = {N:>7}: nf_SPS = {r.nf}  nf_MC = {nf_mc}  falhas perdidas = {nf_mc - r.nf} "
              f"({(nf_mc - r.nf) / nf_mc:.1%});  diagnóstico (pontos seguros com dg/dX1 > 0): "
              f"{int(r.mono_violations[0])}")
    print(f"\ntempo total: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
