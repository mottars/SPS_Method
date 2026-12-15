"""
sps_tempo.py — SPS para confiabilidade dependente do tempo (Pf acumulada)
=========================================================================
Variáveis invariantes no tempo (Z_s) amostradas uma vez; o processo estocástico é
gerado para cada amostra nos instantes t_1..t_n (P[:, k]). Em cada instante roda-se
um SPS no espaço de baixa dimensão (Z_s, P[:, k]).

Pf acumulada (primeira passagem): Pf(0, T) = P[∃k: g(t_k) <= 0] = |∪_k F_k| / N.
Sob monotonicidade, o SPS de cada instante avalia TODA falha daquele instante, então a
união é exata. Amostras que já falharam saem dos instantes seguintes (o SPS num
subconjunto continua exato para o subconjunto): cada SPS conta só as falhas novas.

Gradiente da Pf acumulada: só pontos SEGUROS (que não falham em nenhum instante),
cada um com a menor distância de entrada |t| = |g/g'| entre os instantes em que foi
avaliado (crossing_gradient com side='safe').
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from sps_rbdo import sps_core, crossing_gradient, role_sign


@dataclass
class SPSTimeResult:
    pf: float
    nf: int
    N: int
    failed: np.ndarray            # máscara (N,) das amostras que falham em algum instante
    first_fail: np.ndarray        # instante (índice) da primeira falha, -1 se nunca
    pf_inst: np.ndarray           # falhas NOVAS por instante, divididas por N
    nf_new: np.ndarray            # falhas novas por instante
    evals: list                   # por instante: (idx global, g, fail)
    n_calls: int
    calls_per_step: np.ndarray
    grad: Optional[np.ndarray] = None
    n_calls_grad: int = 0

    def summary(self) -> str:
        s = (f"Pf acumulada = {self.pf:.4e} (nf = {self.nf} / N = {self.N});  "
             f"chamadas de g = {self.n_calls} em {len(self.evals)} instantes "
             f"(média {self.calls_per_step.mean():.0f} por instante)")
        if self.grad is not None:
            s += f"\ndPf/dd = {np.array2string(self.grad, precision=4)}  (+{self.n_calls_grad} chamadas)"
        return s


def sps_time(Zs, roles_s, P, role_p, g_at: Callable, remove_failed: bool = True) -> SPSTimeResult:
    """SPS por instante com união das falhas.

    Zs      : (N, ns) variáveis invariantes no tempo, em coordenada monotônica (ex.: U).
    roles_s : papéis de Zs (+1 capacidade, -1 solicitação, 0 sem influência).
    P       : (N, nt) valores do processo (ou coordenada monotônica dele) nos instantes.
    role_p  : papel do processo.
    g_at    : g_at(idx_global, k) -> g das amostras idx no instante k.
    """
    N, nt = P.shape
    roles = [role_sign(r) for r in roles_s] + [role_sign(role_p)]
    failed = np.zeros(N, dtype=bool)
    first = np.full(N, -1)
    evals, nf_new, calls = [], np.zeros(nt, int), np.zeros(nt, int)
    for k in range(nt):
        act = np.flatnonzero(~failed) if remove_failed else np.arange(N)
        Z = np.column_stack([Zs[act], P[act, k]])
        r = sps_core(Z, roles, lambda loc: g_at(act[loc], k))
        gi = act[r.idx]
        new = gi[r.fail & ~failed[gi]]
        failed[new] = True
        first[new] = k
        nf_new[k] = new.size
        calls[k] = r.n_calls
        evals.append((gi, r.g, r.fail))
    nf = int(failed.sum())
    return SPSTimeResult(pf=nf / N, nf=nf, N=N, failed=failed, first_fail=first,
                         pf_inst=nf_new / N, nf_new=nf_new, evals=evals,
                         n_calls=int(calls.sum()), calls_per_step=calls)


def time_gradient(res: SPSTimeResult, jac_at: Callable, k="auto", n_per_step: Optional[int] = 50,
                  estimator: str = "kth"):
    """dPf/dd da Pf acumulada usando só pontos seguros avaliados.

    jac_at(idx_global, k, g) -> (m, nd) dg/dd nesses pontos no instante k.
    n_per_step: em cada instante, só os n_per_step pontos seguros de menor g (None = todos).
    Para cada amostra segura, usa o instante em que |t| = |g/g'| é menor (por variável).
    k = 'auto' usa o nº TOTAL de falhas acumuladas (res.nf), não o dos pontos passados
    ao estimador (que são todos seguros).
    """
    rows_idx, rows_g, rows_J = [], [], []
    calls = 0
    for kk, (gi, g, f) in enumerate(res.evals):
        ok = ~f & ~res.failed[gi]                       # seguros que não falham em nenhum instante
        sel = np.flatnonzero(ok)
        if sel.size == 0:
            continue
        if n_per_step is not None and sel.size > n_per_step:
            sel = sel[np.argsort(g[sel], kind="stable")[:n_per_step]]
        J = jac_at(gi[sel], kk, g[sel])
        calls += sel.size * J.shape[1]
        rows_idx.append(gi[sel]); rows_g.append(g[sel]); rows_J.append(J)
    if not rows_idx:
        return np.zeros(0), calls
    idx, G, J = np.concatenate(rows_idx), np.concatenate(rows_g), np.vstack(rows_J)
    nd = J.shape[1]
    grad = np.zeros(nd)
    for q in range(nd):                                  # por amostra, o instante mais crítico
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(J[:, q] != 0, np.abs(G / J[:, q]), np.inf)
        order = np.lexsort((t, idx))
        keep = np.ones(order.size, bool)
        keep[1:] = idx[order][1:] != idx[order][:-1]
        o = order[keep]
        grad[q] = crossing_gradient(G[o], J[o, q:q + 1], res.N, k=k, side="safe",
                                    estimator=estimator, nf=res.nf)[0][0]
    res.grad, res.n_calls_grad = grad, calls
    return grad, calls
