"""
main_sps.py — teste do SPS puro (sem gradiente, sem otimização)
================================================================
Para cada caso: roda o SPS, roda Monte Carlo bruto na MESMA amostra e compara
nf, Pf, beta, número de chamadas de g e tempo. Sob monotonicidade, nf deve ser igual.

criado por: RSM

Uso:  python main_sps.py            (N = 1e5)
      python main_sps.py 1000000    (outro N)
"""
import sys
import time
import warnings

import numpy as np
import scipy.stats as st
from scipy import special

from sps_rbdo import sps

warnings.simplefilter("ignore", UserWarning)


def lognormal(mu, sigma):
    """Lognormal parametrizada por média e desvio padrão."""
    z = np.sqrt(np.log1p((sigma / mu) ** 2))
    return st.lognorm(s=z, scale=np.exp(np.log(mu) - 0.5 * z * z))


# ---------------------------------------------------------------------------
# Casos: (nome, g(X), [(distribuição, papel), ...], Pf exata ou None)
# papel: 'capacity' (g cresce com a variável) | 'load' (g decresce) | None (não influi)
# ---------------------------------------------------------------------------
mu_R = 3.0 + 3.0 * np.sqrt(2.0)                  # beta = 3 para R - S

CASES = [
    ("R - S, normais, beta = 3",
     lambda X: X[:, 0] - X[:, 1],
     [(st.norm(mu_R, 1.0), "capacity"), (st.norm(3.0, 1.0), "load")],
     special.ndtr(-3.0)),

    ("R - S1 - S2, lognormais",
     lambda X: X[:, 0] - X[:, 1] - X[:, 2],
     [(lognormal(60, 8), "capacity"), (lognormal(20, 4), "load"), (lognormal(15, 3), "load")],
     None),

    ("R - S, lognormal x Gumbel",
     lambda X: X[:, 0] - X[:, 1],
     [(lognormal(50, 5), "capacity"), (st.gumbel_r(25, 3), "load")],
     None),

    ("R^2 - S1^2 - S2^2 (não linear)",
     lambda X: X[:, 0] ** 2 - X[:, 1] ** 2 - X[:, 2] ** 2,
     [(st.norm(10, 1), "capacity"), (st.norm(4, 1), "load"), (st.norm(4, 1), "load")],
     None),

    ("g1 = X1² X2 / 20 - 1 (benchmark RBDO)",
     lambda X: X[:, 0] ** 2 * X[:, 1] / 20 - 1,
     [(st.norm(3.4541, 0.3), "capacity"), (st.norm(3.2764, 0.3), "capacity")],
     None),

    ("6 variáveis, uma sem influência",
     lambda X: X[:, 0] + X[:, 1] - X[:, 2] - X[:, 3] - 0.5 * X[:, 4] + 0 * X[:, 5],
     [(st.norm(10, 1.5), "capacity"), (st.norm(9, 1.5), "capacity"),
      (st.norm(5, 1), "load"), (st.norm(5, 1), "load"), (st.norm(4, 1), "load"),
      (st.uniform(0, 1), None)],
     None),
]


def run_case(name, g, rand_vars, pf_exact, N, seed=1):
    t0 = time.time()
    r = sps(g, N, rand_vars, seed=seed, gradient=False)
    t_sps = time.time() - t0

    t0 = time.time()
    nf_mc = int(np.count_nonzero(g(r.X) <= 0))       # MC bruto na mesma amostra
    t_mc = time.time() - t0

    ok = "OK" if r.nf == nf_mc else f"DIFERE ({r.nf - nf_mc:+d})"
    print(f"\n{name}")
    print(f"  SPS : nf = {r.nf:6d}  pf = {r.pf:.4e}  beta = {r.beta:.4f}  CoV = {r.cov:.3f}")
    print(f"        camadas = {r.n_layers}, chamadas de g = {r.n_calls} "
          f"({N / r.n_calls:.0f}x menos que MC), tempo = {t_sps:.2f} s")
    print(f"  MC  : nf = {nf_mc:6d}  (mesma amostra, {N} chamadas)  -> {ok}")
    print(f"        tempo = {t_mc*1000:.2f} ms")
    if pf_exact is not None:
        print(f"  exato: pf = {pf_exact:.4e}  beta = {-special.ndtri(pf_exact):.4f}")
    return r.nf == nf_mc


def show_layers(N=10_000):
    """Detalhe das camadas de Pareto para R - S (amostra pequena)."""
    r = sps(lambda X: X[:, 0] - X[:, 1], N,
            [(st.norm(mu_R - 1.5, 1.0), "capacity"), (st.norm(3.0, 1.0), "load")],
            seed=3, gradient=False)
    print(f"\nCamadas de Pareto, R - S, N = {N} (beta ≈ 1,94)")
    print(f"{'camada':>6} {'|AuxX|':>8} {'|xp|':>5} {'falhas':>7} {'removidos':>10}")
    for h in r.history:
        print(f"{h['layer']:>6} {h['n_alive']:>8} {h['n_front']:>5} {h['n_fail']:>7} {h['n_removed']:>10}")
    print(f"total: nf = {r.nf}, chamadas de g = {r.n_calls}")


if __name__ == "__main__":
    N = int(float(sys.argv[1])) if len(sys.argv) > 1 else 100_000
    print(f"SPS x Monte Carlo bruto na mesma amostra, N = {N}")
    results = [run_case(*case, N=N) for case in CASES]
    show_layers()
    print(f"\n{sum(results)}/{len(results)} casos com nf idêntico ao Monte Carlo.")
