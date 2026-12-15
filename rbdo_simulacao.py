"""
rbdo_simulacao.py
=================
RBDO por simulação com amostra fixa (SAA) e otimização baseada em gradiente,
para comparação com o SPS-RBDO (sps_rbdo.py).

Métodos (ambos avaliam g em TODOS os N pontos a cada iteração):

'score'    — Pf por Monte Carlo bruto na amostra fixa e dPf/dd pela função escore
             (razão de verossimilhança):  dPf/dd = E[ I(g <= 0) · ∂ln f_X(x; d)/∂d ].
             Restrição linearizada em beta = -Φ⁻¹(Pf).
             Refs.: Royset e Polak (2004); Lee et al. (2011); Rubinstein e Shapiro (1993).
             Só derivadas pelos parâmetros das distribuições: d não pode entrar em g
             diretamente (o indicador não é diferenciável).

'buffered' — buffered failure probability (Rockafellar e Royset, 2010):
             bPf <= p_t  <=>  q̄_{1-p_t}(-g) <= 0  (superquantil / CVaR).
             Na amostra: v = média dos k = ceil(p_t·N) maiores valores de -g,
             ∂v/∂d = média de -∂g/∂d nesses k pontos (diferenças finitas, n_d·k chamadas).
             bPf >= Pf: o projeto é mais conservador que o de Pf <= p_t.

Laço externo (igual ao do SPS-RBDO, para isolar o efeito do estimador):
programação linear sequencial com região de confiança por variável, passo
rejeitado quando o projeto fica inviável e a previsão erra muito.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy import optimize

from sps_rbdo import RandomVariable, Constraint, beta_from_pf, _phi  # noqa: F401


@dataclass
class SimRBDOResult:
    d: np.ndarray
    f: float
    beta: np.ndarray        # beta = -Φ⁻¹(Pf) na amostra fixa
    pf: np.ndarray
    bpf: np.ndarray         # buffered Pf na amostra fixa
    n_calls: np.ndarray     # chamadas de g por restrição
    cycles: int
    converged: bool
    history: list

    def summary(self) -> str:
        out = [f"d* = {np.array2string(self.d, precision=4)}   f* = {self.f:.4f}   "
               f"ciclos = {self.cycles}   convergiu = {self.converged}"]
        for i in range(self.beta.size):
            out.append(f"  restricao {i + 1}: beta = {self.beta[i]:7.4f}   pf = {self.pf[i]:.4e}   "
                       f"bPf = {self.bpf[i]:.4e}")
        out.append(f"chamadas de g = {int(self.n_calls.sum())}")
        return "\n".join(out)


def score_wrt_mean(rv: RandomVariable, u: np.ndarray, d) -> np.ndarray:
    """∂ln f_X(x; d)/∂μ em cada ponto, escrito em função de u (amostra base).

    normal, desvio fixo          : u/σ
    normal, CoV fixo (σ = cov·μ) : u/σ + (u² - 1)·cov/σ
    lognormal, CoV fixo          : u/(ζ·μ)          (ζ constante, λ = ln μ - ζ²/2)
    """
    mu, sd = rv.moments(d)
    if rv.dist == "normal" and rv.cov is None:
        return u / sd
    if rv.dist == "normal":
        return u / sd + (u * u - 1.0) * rv.cov / sd
    if rv.dist == "lognormal" and rv.cov is not None:
        z = np.sqrt(np.log1p((sd / mu) ** 2))
        return u / (z * mu)
    raise NotImplementedError(f"função escore não implementada para {rv.dist} com estes parâmetros")


class SimRBDO:
    def __init__(self, f: Callable, rvs, constraints, bounds, N: int = 100_000, seed=0,
                 method: str = "score", grad_f: Optional[Callable] = None, h: float = 1e-6,
                 verbose: bool = False):
        if method not in ("score", "buffered"):
            raise ValueError("method deve ser 'score' ou 'buffered'")
        self.f, self._gf, self.method = f, grad_f, method
        self.rvs, self.cons = list(rvs), list(constraints)
        b = np.asarray(bounds, dtype=float)
        self.lb, self.ub = b[:, 0], b[:, 1]
        self.N = int(N)
        self.U = np.random.default_rng(seed).standard_normal((self.N, len(self.rvs)))
        self.h, self.verbose = h, verbose
        self.calls = np.zeros(len(self.cons), dtype=np.int64)
        self.all_idx = np.arange(self.N)

    # ---- utilidades -------------------------------------------------------------------
    def X(self, idx, d):
        return np.column_stack([rv.from_u(self.U[idx, i], d) for i, rv in enumerate(self.rvs)])

    def g(self, i, idx, d):
        self.calls[i] += len(idx)
        return np.asarray(self.cons[i].g(self.X(idx, d), d), dtype=float).reshape(-1)

    def grad_f(self, d):
        if self._gf is not None:
            return np.asarray(self._gf(d), dtype=float)
        e = 1e-6 * np.maximum(1.0, np.abs(d))
        E = np.diag(e)
        return np.array([(self.f(d + E[m]) - self.f(d - E[m])) / (2 * e[m]) for m in range(d.size)])

    # ---- avaliação de uma restrição -----------------------------------------------------
    def evaluate(self, i, d):
        """Devolve (valor s, gradiente ∇s, info) com a restrição na forma s(d) >= 0."""
        c = self.cons[i]
        G = self.g(i, self.all_idx, d)
        fail = G <= 0.0
        nf = int(fail.sum())
        pf = nf / self.N
        k = int(np.ceil(c.pf_t * self.N))
        tail = np.argpartition(-G, -k)[-k:]                    # k maiores valores de -g
        v = float(np.mean(-G[tail]))                            # superquantil q̄_{1-p_t}(-g)
        bpf = self._bpf(G)
        info = dict(nf=nf, pf=pf, bpf=bpf, v=v)

        if self.method == "score":
            grad_pf = np.zeros(d.size)
            if nf:
                for q, rv in enumerate(self.rvs):
                    if rv.mean_dv is not None:
                        s = score_wrt_mean(rv, self.U[fail, q], d)
                        grad_pf[rv.mean_dv] += s.sum() / self.N
            if nf == 0:                                         # sem falhas: beta infinito, sem gradiente
                return np.inf, np.zeros(d.size), info
            pfc = min(nf, self.N - 0.5) / self.N
            b = float(beta_from_pf(pfc))
            info["grad_pf"] = grad_pf
            return b - c.beta_t, -grad_pf / _phi(b), info

        # buffered: restrição -v >= 0, gradiente por diferenças finitas nos k pontos da cauda
        J = np.empty((k, d.size))
        for m in range(d.size):
            hm = self.h * max(1.0, abs(d[m]))
            dh = d.copy()
            dh[m] += hm
            J[:, m] = (self.g(i, tail, dh) - G[tail]) / hm
        grad_v = -J.mean(axis=0)
        return -v, -grad_v, info

    @staticmethod
    def _bpf(G):
        """bPf = min_{a>=0} E[(a·(-g) + 1)_+]  (Rockafellar e Royset, 2010), com z = 0."""
        L = -G
        if np.all(L <= 0):
            return 0.0
        if np.mean(L) >= 0:
            return 1.0
        res = optimize.minimize_scalar(lambda la: np.mean(np.maximum(np.exp(la) * L + 1.0, 0.0)),
                                       bounds=(-30, 30), method="bounded", options={"xatol": 1e-8})
        return float(min(res.fun, 1.0))

    # ---- laço externo -------------------------------------------------------------------
    def run(self, d0, R0: float = 0.5, R_min: float = 1e-4, R_max: float = 2.0,
            max_cycles: int = 60, tol_d: float = 1e-3, tol_s: Optional[float] = None) -> SimRBDOResult:
        d = np.clip(np.asarray(d0, dtype=float), self.lb, self.ub)
        nc = len(self.cons)
        Rv = np.full(d.size, float(R0))
        if tol_s is None:                                      # folga de viabilidade
            tol_s = 0.02 if self.method == "score" else 1e-3
        prev, hist, converged, last_step = None, [], False, np.zeros(d.size)
        cyc = 0
        for cyc in range(1, max_cycles + 1):
            ev = [self.evaluate(i, d) for i in range(nc)]
            s = np.array([e[0] for e in ev])
            gs = np.array([e[1] for e in ev])
            infos = [e[2] for e in ev]
            feas = bool(np.all(s >= -tol_s))
            rejected = False
            if prev is not None:
                pred = prev["s_pred"]
                fin = np.isfinite(pred) & np.isfinite(s)
                scale = 1.0 if self.method == "score" else max(1e-12, np.max(np.abs(prev["s"][np.isfinite(prev["s"])]), initial=1.0))
                err = float(np.max(np.abs(s[fin] - pred[fin]), initial=0.0)) / scale
                big = 0.5                                        # erro de previsão grande
                rejected = bool(err > big and not feas and Rv.max() > R_min)
                if rejected:
                    Rv = np.maximum(0.25 * Rv, R_min)
                else:
                    step_now = d - prev["d"]
                    osc = step_now * last_step < 0
                    Rv[osc] *= 0.5
                    if err > big:
                        Rv *= 0.5
                    elif err < 0.1:
                        Rv[prev["hit"] & ~osc] *= 2.0
                    Rv = np.clip(Rv, R_min, R_max)
                    last_step = step_now
            hist.append(dict(cycle=cyc, d=d.copy(), f=float(self.f(d)), s=s.copy(), feas=feas,
                             rejected=rejected, R=Rv.copy(), calls=int(self.calls.sum()),
                             pf=[x["pf"] for x in infos], bpf=[x["bpf"] for x in infos]))
            if self.verbose:
                print(f"{cyc:>4} f={self.f(d):9.4f} d={np.array2string(d, precision=4)} "
                      f"s={np.array2string(s, precision=4)} R={Rv.max():.4f} calls={int(self.calls.sum())}"
                      f"{' rejeitado' if rejected else ''}")
            if rejected:
                d_c, s_c, gs_c = prev["d"], prev["s"], prev["gs"]
            else:
                if prev is not None and np.max(np.abs(d - prev["d"])) < tol_d and feas:
                    converged = True
                    break
                d_c, s_c, gs_c = d, s, gs
                acc = dict(d=d.copy(), infos=infos)
            step = self._lp(d_c, s_c, gs_c, Rv)
            if np.max(np.abs(step)) < tol_d and feas and not rejected:
                converged = True
                break
            s_pred = s_c + gs_c @ step
            prev = dict(d=d_c.copy(), s=s_c.copy(), gs=gs_c, s_pred=s_pred,
                        hit=np.abs(step) >= Rv * (1 - 1e-6))
            d = np.clip(d_c + step, self.lb, self.ub)

        d, infos = acc["d"], acc["infos"]
        pf = np.array([x["pf"] for x in infos])
        with np.errstate(divide="ignore"):
            beta = np.where(pf > 0, beta_from_pf(np.clip(pf, 1e-300, 1)), np.inf)
        return SimRBDOResult(d=d, f=float(self.f(d)), beta=beta, pf=pf,
                             bpf=np.array([x["bpf"] for x in infos]), n_calls=self.calls.copy(),
                             cycles=cyc, converged=converged, history=hist)

    def _lp(self, d, s, gs, R):
        """min ∇f·Δ  s.a.  s + ∇s·Δ >= 0,  |Δ| <= R,  limites; folga elástica."""
        nd = d.size
        act = np.isfinite(s)
        m = int(act.sum())
        gf = self.grad_f(d)
        lo = np.maximum(self.lb - d, -R)
        hi = np.maximum(np.minimum(self.ub - d, R), lo)
        pen = 1e4 * (np.abs(gf) @ R + 1e-12)
        cvec = np.concatenate([gf, np.full(m, pen)])
        A = np.hstack([-gs[act], -np.eye(m)]) if m else None
        b = s[act] if m else None
        lp = optimize.linprog(cvec, A_ub=A, b_ub=b, bounds=list(zip(lo, hi)) + [(0, None)] * m,
                              method="highs")
        return lp.x[:nd] if lp.status == 0 else np.zeros(nd)
