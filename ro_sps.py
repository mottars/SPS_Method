"""
ro_sps.py — Otimização de risco (RO) com SPS
============================================
min_d  f(d) = C0(d) + Σ_i C_i(d)·Pf_i(d),   lb <= d <= ub

Ciclo (amostra base U fixa, números aleatórios comuns):
  1. SPS no projeto atual d_c para cada modo de falha i -> Pf_i e pontos avaliados.
     Com Pf alta, só num prefixo U[:n] da amostra (até ~nf_target falhas).
     Os prefixos são encaixados e g é guardada por amostra: um ponto avaliado num
     prefixo menor não é reavaliado (nem contado de novo) no prefixo maior.
  2. dPf_i/dd pelo cruzamento (sps_rbdo.crossing_gradient, estimator='kth' ou 'ls'),
     com dg/dd por diferenças finitas nos n_grad pontos avaliados mais próximos de
     g = 0. d pode entrar em g diretamente ou pelas médias das variáveis aleatórias.
  3. Modelo local:  f̃(Δ) = C0(d_c+Δ) + Σ C_i(d_c+Δ)·Φ(-(β_i + ∇β_i·Δ)),  β_i = -Φ⁻¹(Pf_i),
     minimizado em |Δ_m| <= R_m com limites de caixa (L-BFGS-B).
  4. SPS no projeto candidato; aceita se f caiu; R ajustada pela razão
     ρ = redução real / redução prevista (região de confiança clássica).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import optimize, special

from sps_rbdo import SPSRBDO, Constraint, crossing_gradient, beta_from_pf, _phi, sps_core


@dataclass
class ROResult:
    d: np.ndarray
    f: float
    pf: np.ndarray
    nf: np.ndarray
    grad_pf: np.ndarray
    n_calls: np.ndarray
    cycles: int
    converged: bool
    history: list

    def summary(self) -> str:
        s = (f"d* = {np.array2string(self.d, precision=4)}   f* = {self.f:.4f}   ciclos = {self.cycles}"
             f"   convergiu = {self.converged}\n")
        for i in range(self.pf.size):
            s += f"  modo {i + 1}: Pf = {self.pf[i]:.4e} (nf = {self.nf[i]})   dPf/dd = {np.array2string(self.grad_pf[i], precision=4)}\n"
        return s + f"chamadas de g = {int(self.n_calls.sum())}  (por modo: {', '.join(str(int(c)) for c in self.n_calls)})"


class SPSRO(SPSRBDO):
    def __init__(self, C0: Callable, costs: Sequence[Callable], rvs, modes: Sequence[Callable], bounds,
                 N: int = 100_000, seed=0, roles="auto", n_grad: int = 200, k="auto", h: float = 1e-6,
                 nf_target: int | None = 200, n0: int = 2_000, estimator: str = "kth",
                 side: str = "both", verbose: bool = False):
        cons = [Constraint(g, beta_t=3.0, roles=roles if isinstance(roles, str) else roles[i])
                for i, g in enumerate(modes)]
        super().__init__(C0, rvs, cons, bounds, N=N, seed=seed, k=k, side=side, h=h,
                         n_grad=n_grad, fail_cap=None, estimator=estimator, verbose=False)
        self.C0, self.costs, self.verb = C0, list(costs), verbose
        self.nf_target, self.n0 = nf_target, n0
        self.mono_flags = []                          # (projeto d, modo, nº de violações)

    def reliability_prefix(self, i, d):
        """SPS nos prefixos U[:n], n = n0, 4·n0, ... até N; para quando nf >= nf_target.

        Com Pf alta (início da otimização) basta um prefixo pequeno; com Pf baixa usa-se
        a amostra toda. Os prefixos são encaixados: os números aleatórios continuam comuns.
        """
        roles = self.roles(i, d)
        cache = np.full(self.N, np.nan)                       # g já avaliada neste projeto

        def g_at(idx):
            new = idx[np.isnan(cache[idx])]
            if new.size:
                cache[new] = self.g(i, new, d)
            return cache[idx]

        n = self.N if self.nf_target is None else min(self.n0, self.N)
        while True:
            r = sps_core(self.U[:n], roles, g_at)
            if n >= self.N or r.nf >= self.nf_target:
                return r
            n = min(4 * n, self.N)

    # ---- avaliação no projeto d --------------------------------------------------------
    def evaluate(self, d):
        pf, nf, gp, ns = [], [], [], []
        for i in range(len(self.cons)):
            r = self.reliability_prefix(i, d)
            rows = np.arange(r.idx.size)
            if self.n_grad is not None and self.n_grad < rows.size:
                rows = np.argsort(np.abs(r.g), kind="stable")[: self.n_grad]
            if rows.size:
                J = self.jacobian(i, r.idx[rows], r.g[rows], d)
                g_i = crossing_gradient(r.g[rows], J, r.N, self.k, self.side, self.estimator, nf=r.nf)[0]
                nv = self._mono_check(r, rows, J)
                if nv:
                    self.mono_flags.append((np.array(d, float), i, nv))
            else:
                g_i = np.zeros(d.size)
            pf.append(r.pf); nf.append(r.nf); gp.append(g_i); ns.append(r.N)
        pf, gp = np.array(pf), np.array(gp)
        f = float(self.C0(d) + sum(C(d) * p for C, p in zip(self.costs, pf)))
        return dict(d=d.copy(), pf=pf, nf=np.array(nf), gp=gp, f=f, n=np.array(ns))

    def _model(self, ev, Delta):
        d = ev["d"] + Delta
        val = self.C0(d)
        for C, p, g in zip(self.costs, ev["pf"], ev["gp"]):
            if 0.0 < p < 1.0:
                b = float(beta_from_pf(p))
                gb = -g / _phi(b)
                pm = special.ndtr(-(b + gb @ Delta))
            else:
                pm = float(np.clip(p + g @ Delta, 0.0, 1.0))
            val += C(d) * pm
        return float(val)

    # ---- laço externo ------------------------------------------------------------------
    def run(self, d0, R0_frac: float = 0.1, max_cycles: int = 60, tol_frac: float = 1e-4) -> ROResult:
        span = self.ub - self.lb
        R = R0_frac * span
        ev = self.evaluate(np.clip(np.asarray(d0, float), self.lb, self.ub))
        hist = [dict(cycle=0, d=ev["d"], f=ev["f"], pf=ev["pf"], R=R.copy(), calls=int(self.calls.sum()), note="início")]
        converged = False
        cyc = 0
        if self.verb:
            print(f"{'ciclo':>5} {'f':>10} {'d':>24} {'Pf':>24} {'R/faixa':>8} {'chamadas':>9}  nota")
            self._p(hist[-1])
        for cyc in range(1, max_cycles + 1):
            lo = np.maximum(self.lb - ev["d"], -R)
            hi = np.minimum(self.ub - ev["d"], R)
            sc = np.maximum(hi - lo, 1e-300)
            res = optimize.minimize(lambda z: self._model(ev, lo + z * sc), (0.0 - lo) / sc,
                                    method="L-BFGS-B", bounds=[(0.0, 1.0)] * len(lo),
                                    options={"ftol": 1e-15, "gtol": 1e-12})
            Delta = lo + res.x * sc
            pred = ev["f"] - self._model(ev, Delta)
            if pred <= 1e-12 * max(1.0, abs(ev["f"])) or np.all(np.abs(Delta) <= tol_frac * span):
                converged = True
                break
            new = self.evaluate(ev["d"] + Delta)
            rho = (ev["f"] - new["f"]) / pred
            hit = np.abs(Delta) >= R * (1 - 1e-6)
            if new["f"] < ev["f"]:
                ev = new
                if rho > 0.75 and hit.any():
                    R = np.minimum(np.where(hit, 2 * R, R), span)
                elif rho < 0.25:
                    R = 0.5 * R
                note = f"aceito (ρ = {rho:.2f})"
            else:
                R = 0.25 * R
                note = f"rejeitado (ρ = {rho:.2f})"
            hist.append(dict(cycle=cyc, d=ev["d"], f=ev["f"], pf=ev["pf"], R=R.copy(),
                             calls=int(self.calls.sum()), note=note))
            if self.verb:
                self._p(hist[-1])
            if np.all(R <= tol_frac * span):
                converged = True
                break
        if self.mono_flags:
            warnings.warn(f"diagnóstico de monotonicidade: {len(self.mono_flags)} avaliação(ões) com pontos "
                          f"seguros de dg/dx contrário ao papel assumido; o SPS pode subestimar a Pf.")
        return ROResult(d=ev["d"], f=ev["f"], pf=ev["pf"], nf=ev["nf"], grad_pf=ev["gp"],
                        n_calls=self.calls.copy(), cycles=cyc, converged=converged, history=hist)

    def _p(self, h):
        print(f"{h['cycle']:>5} {h['f']:10.4f} {np.array2string(h['d'], precision=4):>24} "
              f"{np.array2string(h['pf'], precision=2):>24} {np.max(h['R'] / (self.ub - self.lb)):8.4f} "
              f"{h['calls']:>9}  {h['note']}")
