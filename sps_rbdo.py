"""
sps_rbdo.py
===========
Successive Pareto Simulation (SPS) + gradiente da Pf por "primeiro cruzamento"
+ RBDO desacoplado com camadas de Pareto fixas.

Hipótese do SPS
---------------
g é monotônica em cada variável aleatória na região ocupada pela amostra:
    +1 ('capacity')  g cresce com x_i    -> pior = valor baixo
    -1 ('load')      g decresce com x_i  -> pior = valor alto
     0               g não depende de x_i (variável fica fora da dominância)
Sob essa hipótese o SPS conta EXATAMENTE as mesmas falhas que Monte Carlo
bruto na mesma amostra, avaliando g só nos pontos das camadas de Pareto.
Se a monotonicidade falha em parte da cauda, o SPS subestima nf, e o erro CRESCE
com N (pontos extremos seguros na região não monotônica removem dominados que
falham). Diagnóstico de custo zero: mono_violations = pontos seguros avaliados com
dg/dx contrário ao papel assumido.

Uso
---
    import scipy.stats as st
    from sps_rbdo import sps, RandomVariable, Constraint, SPSRBDO

    # Pf e dPf/dμ (derivada em relação à locação de cada variável)
    r = sps(lambda X: X[:, 0] - X[:, 1], 100_000,
            [(st.norm(7.24, 1), 'capacity'), (st.norm(3, 1), 'load')], seed=1)
    print(r.pf, r.grad)

    # RBDO: min d1 + d2  s.a.  P[g(X) <= 0] <= Φ(-3),  X_i ~ N(d_i, 0.3)
    rvs = [RandomVariable('normal', std=0.3, mean_dv=0),
           RandomVariable('normal', std=0.3, mean_dv=1)]
    cons = [Constraint(lambda X, d: X[:, 0]**2 * X[:, 1] / 20 - 1, beta_t=3.0)]
    res = SPSRBDO(lambda d: d.sum(), rvs, cons, bounds=[(0, 10)] * 2).run([5.0, 5.0])
    print(res.summary())

Fatos usados no gradiente e no RBDO (mesma hipótese)
-----------------------------------------------------
(a) Todo ponto em falha é avaliado (falhas só saem de AuxX ao serem avaliadas).
(b) Todo ponto não avaliado é dominado por um ponto SEGURO avaliado. Com
    X = T(U; d) monotônica coordenada a coordenada (ex.: média como variável de
    projeto), a dominância não muda com d. Portanto:
      (i)  o primeiro ponto a cruzar g = 0 quando d varia está sempre no
           conjunto avaliado E;
      (ii) a Pf contada só em E é EXATA enquanto nenhum ponto seguro de E entra
           na falha, e é um limite INFERIOR depois disso. Por isso o RBDO usa
           região de confiança e refaz o SPS a cada ciclo.

Gradiente por cruzamento
------------------------
Para cada ponto avaliado j e variável θ_q:  g_j + g'_jq·t = 0  ->  t_j = -g_j/g'_jq.
Ao θ_q crescer através de t_j, Pf salta s_j/N com s_j = -sign(g'_jq)
(+1: ponto seguro entra na falha; -1: ponto em falha sai).
    k = 1, side='forward'  -> fórmula original:  dPf/dθ = s_(1) / (N·t_(1))
    k >= 2                 -> estimador não viesado da taxa de Poisson:
                              dPf/dθ = Σ_{k-1 primeiros} s_j / (c·N·|t|_(k))
                              c = 1 (um lado) ou 2 (side='both', janela [-T, T]).
O estimador com k = 1 tem média infinita (t_(1) ~ Exponencial) e mediana
≈ 1,44× o valor exato; com k >= 3 o CoV é ≈ 1/sqrt(k-2).
Padrão: side='both' e k = 'auto' ≈ 0,15·nf (8 a 30). Só o lado de falha é
completo, mas tem viés de 1ª ordem (densidade decai para dentro da falha); a
janela bilateral cancela esse termo, e k pequeno frente a nf evita a região onde
pontos seguros dominados (não avaliados) começariam a faltar.
Opcional (estimator='ls'): mínimos quadrados pela origem nos k primeiros
cruzamentos, (|t|_(i), saltos acumulados até i / (c·N)), i = 1..k (padrão k = 5),
dividido pelo viés de Poisson ls_bias(k).
Continuidade no modelo de camadas fixas (g_j + J_j·Δ, J fixo): com side='both' e
todos os g' de mesmo sinal, o estimador 'kth' é contínuo em Δ (o número de eventos
na janela é sempre k-1 e |t|_(k) varia continuamente); com side='forward'/'safe'
ou k = 1, ele salta quando um ponto cruza.
"""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy import optimize, special

__all__ = [
    "role_sign", "beta_from_pf", "sps_core", "crossing_gradient", "auto_k",
    "monotonicity_violations", "sps", "SPSResult",
    "RandomVariable", "Constraint", "SPSRBDO", "RBDOResult",
]

# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
_ROLE_MAP = {
    "capacity": 1, "capacidade": 1, "resistance": 1, "resistencia": 1, "resistência": 1,
    "load": -1, "solicitacao": -1, "solicitação": -1, "demand": -1, "carga": -1,
    "none": 0, "": 0, "auto": 0, "?": 0,
}


def role_sign(role) -> int:
    """'capacity' -> +1, 'load' -> -1, None/'none' -> 0 (ou o sinal de um número)."""
    if role is None:
        return 0
    if isinstance(role, str):
        key = role.strip().lower()
        if key not in _ROLE_MAP:
            raise ValueError(f"papel desconhecido: {role!r}")
        return _ROLE_MAP[key]
    return int(np.sign(role))


def beta_from_pf(pf):
    """Índice de confiabilidade generalizado β = -Φ⁻¹(pf)."""
    return -special.ndtri(pf)


def _phi(b):
    return np.exp(-0.5 * b * b) / np.sqrt(2.0 * np.pi)


def monotonicity_violations(J, roles, fail, rtol=1e-8):
    """Conta pontos SEGUROS avaliados cuja derivada dg/dx_q contraria o papel assumido.

    Esses pontos removem dominados sem avaliá-los; se g não é monotônica ali,
    o SPS pode deixar de contar falhas. Custo zero: usa o J já calculado.
    J     : (m, n) dg/dx nos pontos avaliados;  roles: (n,) +1/-1/0;  fail: (m,) bool.
    Retorna array (n,) com o número de violações por variável.
    """
    J = np.asarray(J, dtype=float)
    r = np.asarray(roles, dtype=float)
    scale = rtol * np.maximum(np.abs(J).max(axis=0), 1e-300)
    bad = (J * r < -scale) & (r != 0) & ~np.asarray(fail, dtype=bool)[:, None]
    return bad.sum(axis=0)


# ---------------------------------------------------------------------------
# Frente de Pareto
# ---------------------------------------------------------------------------
def _front_sorted(M: np.ndarray) -> np.ndarray:
    """Índices locais das linhas não dominadas de M (minimização de todas as colunas).

    As linhas devem estar ordenadas pela soma crescente: um ponto só pode ser
    dominado por pontos anteriores, então cada ponto processado pertence à frente
    e o laço roda |frente| vezes, cada passo vetorizado em O(n·k).
    """
    n, k = M.shape
    if n == 0:
        return np.empty(0, dtype=np.intp)
    if k == 0:
        return np.zeros(1, dtype=np.intp)
    idx = np.arange(n)
    W = M
    i = 0
    while i < W.shape[0]:
        keep = np.any(W < W[i], axis=1)       # não (fracamente) dominados por i
        keep[i] = True
        if not keep.all():
            i = int(np.count_nonzero(keep[:i]))
            W, idx = W[keep], idx[keep]
        i += 1
    return idx


# ---------------------------------------------------------------------------
# SPS
# ---------------------------------------------------------------------------
@dataclass
class SPSResult:
    pf: float
    nf: int
    N: int
    idx: np.ndarray                 # índices (na amostra) dos pontos avaliados, na ordem de avaliação
    g: np.ndarray                   # g nesses pontos
    fail: np.ndarray                # True = falha
    layer: np.ndarray               # camada de Pareto de cada ponto avaliado (1, 2, ...)
    n_calls: int                    # avaliações de g (SPS [+ gradiente, se calculado])
    directions: np.ndarray          # +1 capacidade, -1 solicitação, 0 ignorada (após a direção 0)
    history: list = field(default_factory=list)
    grad: Optional[np.ndarray] = None        # dPf/dθ
    grad_info: Optional[list] = None
    J: Optional[np.ndarray] = None           # dg/dθ nos pontos usados no gradiente
    grad_rows: Optional[np.ndarray] = None   # linhas de (idx, g) usadas no gradiente
    mono_violations: Optional[np.ndarray] = None  # pontos seguros com dg/dx contrário ao papel
    truncated: bool = False                  # True: parou em max_fail -> pf é limite inferior
    auto_dirs: Optional[list] = None         # direção 0: sinal adotado e contagem das derivadas por VD0
    X: Optional[np.ndarray] = None
    U: Optional[np.ndarray] = None

    @property
    def n_layers(self) -> int:
        return int(self.layer.max()) if self.layer.size else 0

    @property
    def beta(self) -> float:
        if self.pf <= 0.0:
            return np.inf
        if self.pf >= 1.0:
            return -np.inf
        return float(beta_from_pf(self.pf))

    @property
    def cov(self) -> float:
        return float(np.sqrt((1.0 - self.pf) / (self.N * self.pf))) if self.pf > 0 else np.inf

    def summary(self) -> str:
        s = (f"pf = {self.pf:.4e}  (nf = {self.nf} / N = {self.N}, CoV = {self.cov:.3f}, "
             f"beta = {self.beta:.4f})\n"
             f"camadas = {self.n_layers}, pontos avaliados = {self.idx.size}, "
             f"chamadas de g = {self.n_calls}")
        if self.auto_dirs:
            s += "\ndireção 0: " + "; ".join(
                f"coluna {a['col']} -> {'ambígua (±1)' if a['ambiguous'] else a['sign']}"
                f" ({a['n_pos']}+/{a['n_neg']}-/{a['n_zero']}0 em {a['n_points']} pontos)" for a in self.auto_dirs)
        if self.grad is not None:
            s += "\ndPf/dtheta = " + np.array2string(self.grad, precision=4)
        return s

    def __repr__(self) -> str:
        return "SPSResult(\n  " + self.summary().replace("\n", "\n  ") + "\n)"


def _sps_layers(Z, dirs, g_at, is_fail, max_fail):
    """Filtro de camadas de Pareto com papéis fixos (+1, -1 ou 0 = coluna ignorada)."""
    act = np.flatnonzero(dirs)
    M = Z[:, act] * dirs[act]                   # minimização: "pior" = menor valor
    order = np.argsort(M.sum(axis=1), kind="stable")
    alive, Ma = order, M[order]

    I, G, F, L, hist = [], [], [], [], []
    layer, nf_run, truncated = 0, 0, False
    while alive.size:
        if max_fail is not None and nf_run >= max_fail:
            truncated = True
            break
        layer += 1
        fl = _front_sorted(Ma)                  # xp: pontos não dominados (piores casos)
        fi = alive[fl]
        gv = np.asarray(g_at(fi), dtype=float).reshape(-1)
        fv = np.asarray(is_fail(gv), dtype=bool).reshape(-1)
        rm = np.zeros(alive.size, dtype=bool)
        rm[fl] = True                           # xp sai sempre
        for li in fl[~fv]:                      # xp seguro: seus dominados (mais seguros) saem
            rm |= np.all(Ma >= Ma[li], axis=1)
        I.append(fi); G.append(gv); F.append(fv); L.append(np.full(fi.size, layer))
        hist.append(dict(layer=layer, n_alive=int(alive.size), n_front=int(fi.size),
                         n_fail=int(fv.sum()), n_removed=int(rm.sum())))
        nf_run += int(fv.sum())
        alive, Ma = alive[~rm], Ma[~rm]

    if I:
        return (np.concatenate(I), np.concatenate(G), np.concatenate(F), np.concatenate(L),
                hist, truncated)
    return np.empty(0, np.intp), np.empty(0), np.empty(0, bool), np.empty(0, int), hist, truncated


def sps_core(Z, directions, g_at: Callable, fail: Optional[Callable] = None,
             max_fail: Optional[int] = None, dgdz: Optional[Callable] = None,
             auto_cols=None, rtol: float = 1e-8) -> SPSResult:
    """Núcleo do SPS (filtro de camadas de Pareto).

    Z          : (N, n) amostra em qualquer sistema monotônico crescente com x
                 (espaço U padrão ou o próprio X).
    directions : papel de cada coluna (+1 capacidade, -1 solicitação, 0 ignorada ou,
                 com dgdz, direção desconhecida).
    g_at       : g_at(indices) -> g nesses pontos da amostra.
    fail       : fail(g) -> bool (padrão g <= 0).
    max_fail   : para ao atingir esse nº de falhas (pf vira limite inferior). Útil no RBDO
                 para não gastar avaliações em projetos claramente inviáveis.
    dgdz       : dgdz(indices, cols, g0) -> (len(indices), len(cols)) com dg/dz nas colunas
                 cols, nos pontos indices da amostra (g0 = g nesses pontos; tipicamente uma
                 diferença finita, 1 chamada por ponto e coluna). Sem dgdz, direção 0 =
                 coluna ignorada, como antes.
    auto_cols  : colunas de direção desconhecida (VD0). Padrão: todas as de direção 0; as
                 demais colunas de direção 0 continuam ignoradas.

    Direção 0 (VD0) com dgdz:
      1. frente de Pareto da amostra inteira desconsiderando as VD0. Esses pontos são não
         dominados para qualquer sinal das VD0, ou seja, pertencem à 1ª frente em todos os
         casos;
      2. g e dg/dz_j (j nas VD0) nesses pontos;
      3. por VD0: todas as derivadas não nulas com o mesmo sinal -> esse sinal; todas nulas
         -> coluna ignorada (a variável não afeta g); sinais mistos -> ambígua;
      4. SPS com os sinais definidos; com m VD0 ambíguas, 2^m rodadas (todas as combinações
         de ±1) na mesma amostra, com g em cache (um ponto nunca é avaliado duas vezes), e
         a falha é a união das falhas das rodadas.
      res.auto_dirs guarda o diagnóstico (sinal, nº de derivadas +, −, 0 por VD0).
    """
    Z = np.asarray(Z, dtype=float)
    N = Z.shape[0]
    dirs = np.array([role_sign(r) for r in directions], dtype=int)
    if dirs.size != Z.shape[1]:
        raise ValueError("directions deve ter um papel por coluna de Z")
    is_fail = fail if fail is not None else (lambda gv: gv <= 0.0)
    zero = np.flatnonzero(dirs == 0) if auto_cols is None else \
        np.array([j for j in np.atleast_1d(auto_cols) if dirs[j] == 0], dtype=np.intp)

    if dgdz is None or zero.size == 0:
        idx, g, f, lay, hist, truncated = _sps_layers(Z, dirs, g_at, is_fail, max_fail)
        nf = int(f.sum())
        return SPSResult(pf=nf / N, nf=nf, N=N, idx=idx, g=g, fail=f, layer=lay,
                         n_calls=int(idx.size), directions=dirs, history=hist, truncated=truncated)

    # g em cache: nas várias rodadas, cada ponto da amostra é avaliado no máximo uma vez
    cache: dict = {}

    def g_cached(ix):
        ix = np.asarray(ix, dtype=np.intp)
        new = np.array([i for i in ix if i not in cache], dtype=np.intp)
        if new.size:
            for i, v in zip(new, np.asarray(g_at(new), dtype=float).reshape(-1)):
                cache[int(i)] = float(v)
        return np.array([cache[int(i)] for i in ix])

    # 1-2. frente sem as VD0 e derivadas nas VD0
    act = np.flatnonzero(dirs)
    M = Z[:, act] * dirs[act]
    order = np.argsort(M.sum(axis=1), kind="stable")
    f0 = order[_front_sorted(M[order])]
    g0 = g_cached(f0)
    D = np.asarray(dgdz(f0, zero, g0), dtype=float).reshape(f0.size, zero.size)
    n_dcalls = int(D.size)

    # 3. sinal de cada VD0
    scale = rtol * np.maximum(np.abs(D).max(axis=0), 1e-300)
    pos, neg = (D > scale).sum(axis=0), (D < -scale).sum(axis=0)
    auto, amb = [], []
    for c, j in enumerate(zero):
        if pos[c] and neg[c]:
            s = 0
            amb.append(j)
        else:
            s = 1 if pos[c] else (-1 if neg[c] else 0)
            dirs[j] = s
        auto.append(dict(col=int(j), sign=s, ambiguous=bool(pos[c] and neg[c]), n_points=int(f0.size),
                         n_pos=int(pos[c]), n_neg=int(neg[c]), n_zero=int(f0.size - pos[c] - neg[c])))

    # 4. uma rodada, ou 2^m rodadas para as m VD0 ambíguas
    combos = list(itertools.product((1, -1), repeat=len(amb))) if amb else [()]
    fail_set, layer_of, hist, truncated = set(), {}, [], False
    for combo in combos:
        d = dirs.copy()
        d[amb] = combo
        idx, g, f, lay, h, tr = _sps_layers(Z, d, g_cached, is_fail, max_fail)
        fail_set.update(int(i) for i in idx[f])
        for i, l in zip(idx, lay):
            layer_of.setdefault(int(i), int(l))
        hist.append(dict(directions=d.tolist(), n_eval=int(idx.size), nf=int(f.sum()), layers=h))
        truncated |= tr
    idx = np.fromiter(cache.keys(), dtype=np.intp, count=len(cache))
    g = np.fromiter(cache.values(), dtype=float, count=len(cache))
    f = np.array([int(i) in fail_set for i in idx], dtype=bool)
    lay = np.array([layer_of.get(int(i), 1) for i in idx], dtype=int)
    nf = int(f.sum())
    res = SPSResult(pf=nf / N, nf=nf, N=N, idx=idx, g=g, fail=f, layer=lay,
                    n_calls=int(idx.size) + n_dcalls, directions=dirs, history=hist,
                    truncated=truncated)
    res.auto_dirs = auto
    return res


# ---------------------------------------------------------------------------
# Gradiente por cruzamento
# ---------------------------------------------------------------------------
def auto_k(nf: int) -> int:
    """k recomendado para side='both': ≈ 0,15·nf, entre 8 e 30.

    Calibrado no caso R-S (2D, pior caso de incompletude do lado seguro): janelas
    maiores incluem pontos seguros dominados que o SPS não avalia e viesam para baixo
    (viés observado ≈ -3,5·k²/N); o mínimo 8 limita o CoV (≈ 1/sqrt(k-2)) quando nf é pequeno.
    """
    return int(np.clip(round(0.15 * nf), 8, 30))


_LS_BIAS: dict = {}


def ls_bias(k: int) -> float:
    """Viés do ajuste por mínimos quadrados pela origem num processo de Poisson.

    E[Σ i·x_i / Σ x_i²] com x_i = tempos de chegada de um Poisson de taxa 1 (i = 1..k).
    Divide-se o ajuste por esse fator para torná-lo (aproximadamente) não viesado.
    Calculado uma vez por Monte Carlo com semente fixa (erro < 0,5%) e guardado.
    k = 1: a média é infinita (1/x_1); não há correção.
    """
    k = int(k)
    if k <= 1:
        return 1.0
    if k not in _LS_BIAS:
        x = np.cumsum(np.random.default_rng(20261210).exponential(size=(200_000, k)), axis=1)
        _LS_BIAS[k] = float(np.mean((x @ np.arange(1, k + 1)) / np.sum(x * x, axis=1)))
    return _LS_BIAS[k]


def crossing_gradient(G, J, N: int, k="auto", side: str = "both", estimator: str = "kth",
                      nf: Optional[int] = None):
    """dPf/dθ pelos pontos que cruzam g = 0 (ver cabeçalho do módulo).

    G    : (m,) valores de g nos pontos avaliados.
    J    : (m, nθ) dg/dθ nesses pontos (diferenças finitas).
    k    : nº de eventos usados; 'auto' -> auto_k(nf) para 'kth', 5 para 'ls'.
           k=1 com side='forward' reproduz a fórmula original (1/N)/dx_min.
    side : 'both' (recomendado), 'forward', 'backward' ou 'safe'.
           'safe': só pontos SEGUROS (g > 0), cada um entrando na falha a |t| = |g/g'|
           na direção que reduz g; janela de um lado (c = 1). Não precisa de pontos em
           falha "saindo" — útil na Pf acumulada no tempo (união de falhas).
    estimator : 'kth' — (soma dos saltos dos k-1 primeiros eventos) / (c·N·|t|_(k));
                'ls'  — mínimos quadrados pela origem nos k primeiros eventos:
                        x_i = |t|_(i),  y_i = (saltos acumulados até i)/(c·N),
                        dPf/dθ = Σ x_i·y_i / Σ x_i² / ls_bias(k).
                Com o mesmo k, os dois têm a mesma variância num processo de Poisson
                (o k-ésimo usa a estatística suficiente); 'ls' sem a correção ls_bias
                superestima (+92% com k=2, +44% com k=3, +22% com k=5).
    nf   : nº de falhas da amostra para o k automático (padrão: falhas em G). Passe-o
           quando G não contém todas as falhas (ex.: side='safe' ou só os pontos próximos).
    Retorna (grad (nθ,), info por variável).
    """
    G = np.asarray(G, dtype=float).reshape(-1)
    J = np.asarray(J, dtype=float).reshape(G.size, -1)
    if side not in ("forward", "backward", "both", "safe"):
        raise ValueError("side deve ser 'forward', 'backward', 'both' ou 'safe'")
    if estimator not in ("kth", "ls"):
        raise ValueError("estimator deve ser 'kth' ou 'ls'")
    if isinstance(k, str):
        if estimator == "ls":
            k = 5
        else:
            k = auto_k(int(np.count_nonzero(G <= 0.0)) if nf is None else int(nf))
    c = 2.0 if side == "both" else 1.0
    grad = np.zeros(J.shape[1])
    info = []
    for q in range(J.shape[1]):
        Jq = J[:, q]
        nz = Jq != 0.0
        t = np.full(G.size, np.nan)
        t[nz] = -G[nz] / Jq[nz]                 # g_j + g'_j·t = 0
        s = -np.sign(Jq)                        # salto de Pf (x 1/N) com θ crescente
        if side == "forward":
            sel, dist = nz & (t > 0), t
        elif side == "backward":
            sel, dist = nz & (t < 0), -t
        elif side == "safe":
            sel, dist = nz & (G > 0.0), np.abs(t)
        else:
            sel, dist = nz, np.abs(t)
        cand = np.flatnonzero(sel)
        if cand.size == 0:
            info.append(dict(n_events=0))
            continue
        o = cand[np.argsort(dist[cand], kind="stable")]
        if estimator == "ls" and int(k) >= 2 and o.size >= 2:
            kk = min(int(k), o.size)
            x = dist[o[:kk]]
            y = np.cumsum(s[o[:kk]]) / (c * N)
            xx = float(x @ x)
            grad[q] = float(x @ y) / max(xx, np.finfo(float).tiny) / ls_bias(kk)
            info.append(dict(n_events=int(o.size), k_used=kk, T=float(x[-1]),
                             first=int(o[0]), t_first=float(x[0])))
            continue
        if k <= 1 or o.size == 1:
            num, T, used = s[o[0]], dist[o[0]], 1
        else:
            kk = min(int(k), o.size)
            num, T, used = s[o[:kk - 1]].sum(), dist[o[kk - 1]], kk
        T = max(float(T), np.finfo(float).tiny)
        grad[q] = num / (c * N * T)
        info.append(dict(n_events=int(o.size), k_used=used, T=T,
                         first=int(o[0]), t_first=float(dist[o[0]])))
    return grad, info


# ---------------------------------------------------------------------------
# Interface direta (g, N, variáveis aleatórias)
# ---------------------------------------------------------------------------
def _x_from_u(dist, u):
    """x = F⁻¹(Φ(u)) com precisão nas duas caudas (dist: scipy.stats congelada)."""
    x = np.empty_like(u, dtype=float)
    neg = u < 0
    x[neg] = dist.ppf(special.ndtr(u[neg]))
    x[~neg] = dist.isf(special.ndtr(-u[~neg]))
    return x


def sps(g: Callable, N: int, rand_vars, fail_fun: Optional[Callable] = None, seed=None,
        gradient: bool = True, k="auto", side: str = "both", h: float = 1e-6,
        n_grad: Optional[int] = None, estimator: str = "kth", verbose: bool = False,
        auto_dir: bool = True) -> SPSResult:
    """SPS com amostra única + dPf/dμ_i por cruzamento.

    g         : g(X) com X (m, n) -> (m,).
    N         : tamanho da amostra.
    rand_vars : lista de (distribuição scipy.stats congelada, papel),
                papel em {'capacity', 'load', 'auto', None} ou +1/-1/0 (0 = 'auto').
    fail_fun  : critério de falha (g <= 0). O gradiente supõe a fronteira em g = 0.
    gradient  : calcula dPf/dμ_i = derivada em relação à locação de cada variável
                (translação da coluna i da amostra inteira).
    k, side   : estimador de cruzamento; k=1 e side='forward' é a fórmula original.
    estimator : 'kth' (padrão) ou 'ls' (mínimos quadrados nos k primeiros cruzamentos).
    h         : passo da diferença finita, relativo ao desvio padrão de cada variável.
    n_grad    : usa só os n_grad pontos com menor |g| (None = todos os avaliados).
    auto_dir  : papel 0 (número) ou 'auto' = direção desconhecida, detectada pelo sinal de dg/dx na
                1ª frente (ver sps_core); None/'none' = variável ignorada, como antes.
                auto_dir=False: papel 0 também = ignorada.
    """
    rng = np.random.default_rng(seed)
    dists = [rv for rv, _ in rand_vars]
    dirs = [role_sign(r) for _, r in rand_vars]
    n = len(dists)
    U = rng.standard_normal((N, n))
    X = np.column_stack([_x_from_u(dists[i], U[:, i]) for i in range(n)])
    calls = 0

    def g_at(idx):
        nonlocal calls
        calls += idx.size
        return np.asarray(g(X[idx]), dtype=float).reshape(-1)

    def dgdz(idx, cols, g0):
        nonlocal calls
        D = np.empty((idx.size, len(cols)))
        for c, q in enumerate(cols):
            hq = h * max(float(dists[q].std()), 1e-12)
            Xh = X[idx].copy()
            Xh[:, q] += hq
            D[:, c] = (np.asarray(g(Xh), dtype=float).reshape(-1) - g0) / hq
            calls += idx.size
        return D

    auto_cols = [i for i, (_, r) in enumerate(rand_vars)
                 if r is not None and dirs[i] == 0 and not (isinstance(r, str) and r.strip().lower() in ("none", ""))]
    res = sps_core(U, dirs, g_at, fail_fun, dgdz=dgdz if (auto_dir and auto_cols) else None,
                   auto_cols=auto_cols)
    dirs = res.directions
    res.X, res.U = X, U
    if gradient and res.idx.size:
        rows = np.arange(res.idx.size)
        if n_grad is not None and n_grad < rows.size:
            rows = np.argsort(np.abs(res.g), kind="stable")[:n_grad]
        Xe, Ge = X[res.idx[rows]], res.g[rows]
        J = np.empty((rows.size, n))
        for q in range(n):
            hq = h * max(float(dists[q].std()), 1e-12)
            Xh = Xe.copy()
            Xh[:, q] += hq
            J[:, q] = (np.asarray(g(Xh), dtype=float).reshape(-1) - Ge) / hq
            calls += rows.size
        res.grad, res.grad_info = crossing_gradient(Ge, J, N, k=k, side=side, estimator=estimator,
                                                    nf=res.nf)
        res.J, res.grad_rows = J, rows
        res.mono_violations = monotonicity_violations(J, dirs, res.fail[rows])
        if res.mono_violations.any():
            warnings.warn(f"monotonicidade violada em pontos seguros avaliados "
                          f"(por variável: {res.mono_violations.tolist()}); o SPS pode subestimar nf.")
    res.n_calls = calls
    if verbose:
        print(res.summary())
    return res


# ---------------------------------------------------------------------------
# RBDO
# ---------------------------------------------------------------------------
@dataclass
class RandomVariable:
    """Variável aleatória com parâmetros que podem depender do projeto d.

    dist    : 'normal' | 'lognormal' | 'gumbel' (máximos) | 'truncnormal' (normal truncada em 0;
              mean/std são os parâmetros da normal original)
    mean    : média fixa (usada se mean_dv is None)
    std     : desvio padrão fixo (ou use cov para CoV constante)
    cov     : coeficiente de variação constante (std = cov·|média|)
    mean_dv : índice da variável de projeto que é a média (média = d[mean_dv])
    """
    dist: str = "normal"
    mean: float = 0.0
    std: Optional[float] = 1.0
    cov: Optional[float] = None
    mean_dv: Optional[int] = None
    name: str = ""

    def moments(self, d):
        mu = float(d[self.mean_dv]) if self.mean_dv is not None else float(self.mean)
        sd = self.cov * abs(mu) if self.cov is not None else float(self.std)
        return mu, sd

    def from_u(self, u, d):
        mu, sd = self.moments(d)
        u = np.asarray(u, dtype=float)
        if self.dist == "normal":
            return mu + sd * u
        if self.dist == "lognormal":
            z = np.sqrt(np.log1p((sd / mu) ** 2))
            return np.exp(np.log(mu) - 0.5 * z * z + z * u)
        if self.dist == "gumbel":
            b = sd * np.sqrt(6.0) / np.pi
            return mu - 0.5772156649015329 * b - b * np.log(-special.log_ndtr(u))
        if self.dist == "truncnormal":                       # normal truncada em x >= 0
            pa = special.ndtr(-mu / sd)
            p = pa + special.ndtr(u) * (1.0 - pa)
            return mu + sd * special.ndtri(np.clip(p, 1e-300, 1.0 - 1e-16))
        raise ValueError(f"distribuição não suportada: {self.dist}")


@dataclass
class Constraint:
    """Restrição probabilística  P[g(X, d) <= 0] <= Φ(-beta_t)."""
    g: Callable                 # g(X, d) -> (m,)
    beta_t: float = 3.0
    roles: object = "auto"      # 'auto' (detecta por DF na mediana) ou um papel por variável aleatória
    name: str = ""

    @property
    def pf_t(self) -> float:
        return float(special.ndtr(-self.beta_t))


@dataclass
class RBDOResult:
    d: np.ndarray
    f: float
    beta: np.ndarray
    pf: np.ndarray
    nf: np.ndarray
    grad_pf: np.ndarray         # dPf_i/dd no projeto final (linha i = restrição i)
    n_calls: np.ndarray         # chamadas de g por restrição (papéis + SPS + gradientes)
    cycles: int
    converged: bool
    history: list
    sps: list                   # SPSResult de cada restrição no projeto final

    def summary(self) -> str:
        out = [f"d* = {np.array2string(self.d, precision=4)}   f* = {self.f:.4f}   "
               f"ciclos = {self.cycles}   convergiu = {self.converged}"]
        for i in range(self.beta.size):
            out.append(f"  restricao {i + 1}: beta = {self.beta[i]:7.4f}   pf = {self.pf[i]:.4e}   "
                       f"nf = {self.nf[i]:5d}   dPf/dd = {np.array2string(self.grad_pf[i], precision=4)}")
        out.append(f"chamadas de g = {int(self.n_calls.sum())}  (por restricao: "
                   f"{', '.join(str(int(c)) for c in self.n_calls)})")
        return "\n".join(out)


class SPSRBDO:
    """RBDO desacoplado com SPS e camadas de Pareto fixas.

    Ciclo c (projeto d_c):
      1. SPS em d_c para cada restrição -> conjunto avaliado E_i (camadas analisadas).
      2. Gradientes dg/dd por diferenças finitas em cada ponto de E_i.
      3. Otimização interna com E_i FIXO: Pf_i(d) = #{j em E_i : g_ij(d) <= 0}/N e
         dPf_i/dd pelo cruzamento; SLP com limites de passo dentro da região de
         confiança |d - d_c| <= R, restrição linearizada em beta = -Φ⁻¹(Pf), que é
         quase linear em d.
           inner='linear': g_ij(d) = g_ij + J_ij·(d - d_c)  -> zero chamadas de g
           inner='exact' : reavalia g (e J) nos pontos fixos a cada iteração interna
         Validade: a Pf contada em E só é exata enquanto nenhum ponto seguro de E cruza
         (depois vira limite inferior e satura em |E|/N). O modelo é usado enquanto
         cruzam no máximo cross_frac dos pontos seguros de E; o passo que sairia dessa
         região é dado por extrapolação linear em beta a partir do último ponto válido.
      4. SPS no novo projeto (truncado em fail_cap·Pf_alvo·N falhas). R é ajustada pela
         concordância beta previsto x real; o passo é rejeitado se o projeto ficou
         inviável e muito pior que o previsto.
    Amostra base U fixa (números aleatórios comuns): mudar d translada/escala a amostra
    inteira, sem reamostrar.
    Estimador do gradiente: k, side e estimator como em crossing_gradient (padrão:
    k-ésimo cruzamento, k automático, dois lados; estimator='ls' = mínimos quadrados).
    n_grad: limita o modelo aos n_grad pontos de menor |g|; as falhas fora deles continuam
    contadas na Pf do modelo.
    """

    def __init__(self, f: Callable, rvs, constraints, bounds, N: int = 100_000, seed=0,
                 grad_f: Optional[Callable] = None, k="auto", side: str = "both",
                 inner: str = "linear", h: float = 1e-6, n_grad: Optional[int] = None,
                 cross_frac: Optional[float] = 0.5, fail_cap: Optional[float] = 20.0,
                 estimator: str = "kth", verbose: bool = True):
        if inner not in ("linear", "exact"):
            raise ValueError("inner deve ser 'linear' ou 'exact'")
        if estimator not in ("kth", "ls"):
            raise ValueError("estimator deve ser 'kth' ou 'ls'")
        self.estimator = estimator
        self.f, self._gf = f, grad_f
        self.rvs, self.cons = list(rvs), list(constraints)
        b = np.asarray(bounds, dtype=float)
        self.lb, self.ub = b[:, 0], b[:, 1]
        self.N = int(N)
        self.U = np.random.default_rng(seed).standard_normal((self.N, len(self.rvs)))
        self.k, self.side, self.inner, self.h, self.n_grad = k, side, inner, h, n_grad
        self.cross_frac, self.fail_cap = cross_frac, fail_cap
        self.verbose = verbose
        self.calls = np.zeros(len(self.cons), dtype=np.int64)

    # ---- amostra e funções ----------------------------------------------------------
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
        return np.array([(self.f(d + E[m]) - self.f(d - E[m])) / (2.0 * e[m]) for m in range(d.size)])

    def roles(self, i, d):
        """Papéis das variáveis para a restrição i (fixos ou detectados na mediana)."""
        c = self.cons[i]
        if not (isinstance(c.roles, str) and c.roles == "auto"):
            return np.array([role_sign(r) for r in c.roles], dtype=int)
        n = len(self.rvs)
        x0 = np.array([float(rv.from_u(0.0, d)) for rv in self.rvs])
        sd = np.array([rv.moments(d)[1] for rv in self.rvs])
        P = np.tile(x0, (n + 1, 1))
        P[np.arange(1, n + 1), np.arange(n)] += 1e-3 * sd
        gv = np.asarray(c.g(P, d), dtype=float).reshape(-1)
        self.calls[i] += n + 1
        dg = gv[1:] - gv[0]
        tol = 1e-10 * max(1.0, abs(gv[0]))
        return np.where(dg > tol, 1, np.where(dg < -tol, -1, 0))

    def reliability(self, i, d) -> SPSResult:
        c = self.cons[i]
        mf = None if self.fail_cap is None else int(np.ceil(self.fail_cap * c.pf_t * self.N))
        return sps_core(self.U, self.roles(i, d), lambda idx: self.g(i, idx, d), max_fail=mf)

    def jacobian(self, i, idx, G, d):
        """dg/dd por diferenças finitas progressivas em cada ponto (|idx|·n_d chamadas)."""
        J = np.empty((idx.size, d.size))
        for m in range(d.size):
            hm = self.h * max(1.0, abs(d[m]))
            dh = d.copy()
            dh[m] += hm
            J[:, m] = (self.g(i, idx, dh) - G) / hm
        return J

    def _mono_check(self, r, rows, J):
        """Diagnóstico de monotonicidade (custo zero) para VAs cuja média é variável de projeto.

        Para X_q normal com desvio fixo (translação) ou lognormal com CoV fixo (escala),
        dg/dd_m tem o sinal de dg/dx_q; supõe que d_m entra em g só através de X_q.
        """
        cols, roles = [], []
        for q, rv in enumerate(self.rvs):
            pure = (rv.dist == "normal" and rv.cov is None) or (rv.dist == "lognormal" and rv.cov is not None)
            if rv.mean_dv is not None and pure and r.directions[q] != 0:
                cols.append(rv.mean_dv)
                roles.append(r.directions[q])
        if not cols:
            return 0
        return int(monotonicity_violations(J[:, cols], roles, r.fail[rows]).sum())

    def verify_mc(self, d):
        """nf por Monte Carlo bruto na MESMA amostra (todas as N linhas; não conta chamadas)."""
        X = self.X(np.arange(self.N), d)
        return np.array([int(np.count_nonzero(np.asarray(c.g(X, d)).reshape(-1) <= 0.0))
                         for c in self.cons])

    # ---- modelo de camadas fixas ------------------------------------------------------
    def _model(self, Delta, E, d_c):
        """(nf, dPf/dd) de cada restrição no modelo de camadas fixas, em d_c + Delta.

        E_i = (idx, G, J, nf_fora): nf_fora = falhas do SPS que ficaram fora de idx
        (só quando n_grad limita as linhas); elas continuam contadas como falhas.
        """
        out = []
        for i, (idx, G, J, nf_off) in enumerate(E):
            if idx.size == 0:
                out.append((nf_off, np.zeros(d_c.size)))
                continue
            if self.inner == "linear" or not np.any(Delta):
                Gd, Jd = G + J @ Delta, J
            else:
                d = d_c + Delta
                Gd = self.g(i, idx, d)
                Jd = self.jacobian(i, idx, Gd, d)
            nf = nf_off + int(np.count_nonzero(Gd <= 0.0))
            gp, _ = crossing_gradient(Gd, Jd, self.N, self.k, self.side, self.estimator, nf=nf)
            out.append((nf, gp))
        return out

    def _valid(self, Delta, E):
        """Modelo válido: em cada restrição cruzaram no máximo cross_frac dos pontos seguros de E."""
        if self.cross_frac is None:
            return True
        for idx, G, J, _ in E:
            safe = G > 0.0
            ns = int(safe.sum())
            if ns == 0:
                continue
            ncross = int(np.count_nonzero(safe & (G + J @ Delta <= 0.0)))   # previsão linear
            if ncross > max(1.0, self.cross_frac * ns):
                return False
        return True

    def _beta(self, nf, gp):
        if nf == 0:
            return np.inf, np.zeros_like(gp)
        pf = min(nf, self.N - 0.5) / self.N
        b = float(beta_from_pf(pf))
        return b, -gp / _phi(b)

    def _inner(self, d_c, E, R, max_it=60, tol=1e-6):
        """SLP no modelo de camadas fixas, dentro da região de confiança |Δ_m| <= R_m.

        Enquanto o modelo é válido, itera nele (Pf exata em E). Se o passo do LP sairia da
        região de validade, ele é aceito como passo de EXTRAPOLAÇÃO (linearização em beta
        no último ponto válido, que não satura) e o laço interno termina ali.
        R pode ser escalar ou um vetor (um limite por variável de projeto).
        """
        nd = d_c.size
        R = np.broadcast_to(np.asarray(R, dtype=float), (nd,)).copy()
        bt = np.array([c.beta_t for c in self.cons])
        Delta = np.zeros(nd)
        move = R.copy()
        prev = np.zeros(nd)
        extrap = None
        it = 0
        for it in range(1, max_it + 1):
            d = d_c + Delta
            bg = [self._beta(nf, gp) for nf, gp in self._model(Delta, E, d_c)]
            beta = np.array([b for b, _ in bg])
            gb = np.array([v for _, v in bg])
            act = np.isfinite(beta)
            gf = self.grad_f(d)
            lo = np.maximum(self.lb - d, np.maximum(-move, -R - Delta))
            hi = np.maximum(np.minimum(self.ub - d, np.minimum(move, R - Delta)), lo)
            m = int(act.sum())
            pen = 1e4 * (np.abs(gf) @ R + 1e-12)                       # folga elástica (sempre viável)
            cvec = np.concatenate([gf, np.full(m, pen)])
            A = np.hstack([-gb[act], -np.eye(m)]) if m else None
            b = (beta[act] - bt[act]) if m else None
            lp = optimize.linprog(cvec, A_ub=A, b_ub=b,
                                  bounds=list(zip(lo, hi)) + [(0, None)] * m, method="highs")
            step = lp.x[:nd] if lp.status == 0 else np.zeros(nd)
            if not self._valid(Delta + step, E):                      # sai da validade: extrapola e para
                extrap = np.where(act, beta + gb @ step, np.inf)
                Delta = Delta + step
                break
            move[step * prev < 0] *= 0.5                              # oscilação -> reduz o passo
            Delta = Delta + step
            prev = step
            if np.max(np.abs(step)) <= tol * max(1.0, R.max()):
                break
        beta_pred = np.array([self._beta(nf, gp)[0] for nf, gp in self._model(Delta, E, d_c)])
        if extrap is not None:                                        # previsão linear onde existe
            beta_pred = np.where(np.isfinite(extrap), extrap, beta_pred)
        hit = np.abs(Delta) >= R * (1.0 - 1e-6)
        return Delta, beta_pred, hit, extrap is not None, it

    # ---- laço externo -----------------------------------------------------------------
    def run(self, d0, R0: float = 0.5, R_min: float = 1e-4, R_max: float = 2.0,
            max_cycles: int = 40, tol_d: float = 1e-3, tol_beta: float = 0.02) -> RBDOResult:
        """Laço externo. Região de confiança com um limite por variável de projeto (R_m):
        x0,25 se o passo é rejeitado; x0,5 se a previsão de beta erra > 0,5 ou se o passo
        externo troca de sinal na variável m (oscilação, típica de ótimo em fronteira curva);
        x2 se a previsão acerta (< 0,1) e o passo encostou no limite sem oscilar.
        """
        d = np.clip(np.asarray(d0, dtype=float), self.lb, self.ub)
        bt = np.array([c.beta_t for c in self.cons])
        cap = bt + 1.5
        Rv = np.full(d.size, float(R0))
        prev, hist, converged, acc = None, [], False, None
        last_step = np.zeros(d.size)
        cyc = 0
        if self.verbose:
            print(f"{'ciclo':>5} {'f':>9} {'d':>22} {'beta (SPS)':>28} {'max R':>7} {'chamadas':>9}  nota")
        for cyc in range(1, max_cycles + 1):
            rel = [self.reliability(i, d) for i in range(len(self.cons))]
            beta = np.array([r.beta for r in rel])                   # truncado: limite superior de beta
            err, rejected = np.nan, False
            if prev is not None:                                      # região de confiança
                err = float(np.max(np.abs(np.minimum(beta, cap) - np.minimum(prev["beta_pred"], cap))))
                rejected = bool(err > 0.5 and np.any(beta < bt - tol_beta) and Rv.max() > R_min)
                if rejected:
                    Rv = np.maximum(0.25 * Rv, R_min)
                else:
                    step_now = d - prev["d"]
                    osc = step_now * last_step < 0
                    Rv[osc] *= 0.5
                    if err > 0.5:
                        Rv *= 0.5
                    elif err < 0.1:
                        grow = prev["hit"] & ~osc
                        Rv[grow] *= 2.0
                    Rv = np.clip(Rv, R_min, R_max)
                    last_step = step_now
            feas = bool(np.all(beta >= bt - tol_beta))
            rec = dict(cycle=cyc, d=d.copy(), f=float(self.f(d)), beta=beta.copy(),
                       nf=np.array([r.nf for r in rel]), truncated=[r.truncated for r in rel],
                       R=Rv.copy(), err=err, rejected=rejected, n_eval=np.array([r.idx.size for r in rel]),
                       calls=None, mono=None)
            if rejected:                                              # volta ao centro anterior
                rec["calls"] = int(self.calls.sum())
                hist.append(rec)
                self._print(rec, "rejeitado")
                d_c, E = prev["d"], prev["E"]
                Delta, beta_pred, hit, _, _ = self._inner(d_c, E, Rv)
                prev = dict(prev, beta_pred=beta_pred, hit=hit)
                d = np.clip(d_c + Delta, self.lb, self.ub)
                continue
            E, mono = [], []
            for i, r in enumerate(rel):
                rows = np.arange(r.idx.size)
                if self.n_grad is not None and self.n_grad < rows.size:
                    rows = np.argsort(np.abs(r.g), kind="stable")[: self.n_grad]
                idx, G = r.idx[rows], r.g[rows]
                J = self.jacobian(i, idx, G, d)
                E.append((idx, G, J, r.nf - int(np.count_nonzero(r.fail[rows]))))
                mono.append(self._mono_check(r, rows, J))
            grad_pf = np.array([crossing_gradient(G, J, self.N, self.k, self.side, self.estimator,
                                                  nf=r.nf)[0] for (_, G, J, _), r in zip(E, rel)])
            rec.update(calls=int(self.calls.sum()), mono=mono)
            hist.append(rec)
            acc = dict(d=d.copy(), rel=rel, grad_pf=grad_pf)
            if prev is not None and np.max(np.abs(d - prev["d"])) < tol_d and feas:
                converged = True
                self._print(rec, "convergiu")
                break
            Delta, beta_pred, hit, extrap, _ = self._inner(d, E, Rv)
            self._print(rec, "passo de extrapolação" if extrap else "")
            if np.max(np.abs(Delta)) < tol_d and feas:
                converged = True
                break
            prev = dict(d=d.copy(), beta_pred=beta_pred, hit=hit, E=E)
            d = np.clip(d + Delta, self.lb, self.ub)
        flagged = [h["mono"] for h in hist if h["mono"] is not None and any(h["mono"])]
        if flagged:
            warnings.warn(f"diagnóstico de monotonicidade: pontos seguros avaliados com dg/dx contrário "
                          f"ao papel em {len(flagged)} ciclo(s) (máx. por restrição: "
                          f"{np.max(np.array(flagged), axis=0).tolist()}). Confira com verify_mc().")
        rel, d = acc["rel"], acc["d"]
        return RBDOResult(d=d, f=float(self.f(d)), beta=np.array([r.beta for r in rel]),
                          pf=np.array([r.pf for r in rel]), nf=np.array([r.nf for r in rel]),
                          grad_pf=acc["grad_pf"], n_calls=self.calls.copy(), cycles=cyc,
                          converged=converged, history=hist, sps=rel)

    def _print(self, rec, note):
        if not self.verbose:
            return
        bs = " ".join(f"{b:8.4f}" if np.isfinite(b) else "     inf" for b in rec["beta"])
        print(f"{rec['cycle']:>5} {rec['f']:9.4f} {np.array2string(rec['d'], precision=4):>22} {bs:>28} "
              f"{np.max(rec['R']):7.4f} {rec['calls']:>9}  {note}")
