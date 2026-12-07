"""
main_concreto_armado.py — SPS em um caso prático de concreto armado (NBR 6118)
==============================================================================
Viga biapoiada e pilar de pórtico de um edifício de escritórios, dimensionados pela
NBR 6118, com as estatísticas da calibração das normas brasileiras de Santiago,
Kroetz e Beck (2019). Cada verificação do projeto vira um estado limite, e o
conjunto vira um sistema em série (ELU e ELS). Para cada um, compara:

  MC   Monte Carlo bruto em amostra independente e grande (referência)
  FORM iHL-RF; no sistema, aproximação de 1ª ordem pela normal multivariada
  SPS  sps_core na amostra comum; o MC bruto na MESMA amostra confere a contagem

Verificações
  ELU-1  flexão da viga            g = θRm·MR(fc, fy) − θE·(G·gk + Q50·qk)·L²/8
  ELU-2  cortante da viga          g = θRv·(Vc + Vsw) − θE·(G·gk + Q50·qk)·L/2
  ELU-3  flexo-compressão do pilar g = θRp·MR(P; fc, fy) − θE·(e·P + W50·Mwk),  P = G·Ngk + Qapt·Nqk
  ELS-1  flecha (Branson + fluência simplificada da NBR 6118)   g = L/250 − θδ·a0·(1 + αf)
  ELS-2  abertura de fissuras (NBR 6118, item 17.3.3.2)        g = wlim − θw·wk

Coordenadas da SPS. A dominância só exige monotonicidade em cada coordenada. As
cargas G e Q entram em g apenas pela carga total (viga) ou pela força normal P
(pilar), combinações lineares baratas que viram uma coordenada só (o modelo de
resistência nunca é agregado). Isso reduz a dimensão das frentes de Pareto sem
mudar o resultado, que continua igual ao do MC na mesma amostra.

Pilar: caso NÃO monotônico. Abaixo do ponto de balanceamento a força normal
aumenta o momento resistente (carga permanente favorável, a mesma razão da
combinação com γg = 1,0 da NBR 6118); acima dele, diminui. Com h(P) = θRp·MR(P) − θE·e·P
unimodal em P e P* = argmax h:
    g = min(g↑, g↓),   g↑ = h(min(P, P*)) − θE·W·Mwk,   g↓ = h(max(P, P*)) − θE·W·Mwk.
g↑ é monotônica com P favorável e g↓ com P desfavorável, e nas demais variáveis
com os papéis usuais. A falha é a união {g↑ ≤ 0} ∪ {g↓ ≤ 0}: um sistema em série
de dois estados limites monotônicos, análogo às duas combinações da norma. A SPS
de cada um, na mesma amostra, classifica todos os pontos, e a união é exata.

Uso:  python main_concreto_armado.py               (N_SPS = 1e6, MC de referência 1e7 no ELU)
      python main_concreto_armado.py 2e5 2e6       (N_SPS e N_ref menores, para teste rápido)
"""
import itertools
import sys
import time
import warnings

import numpy as np
import scipy.stats as st
from scipy import optimize, special

from sps_rbdo import sps_core, beta_from_pf

warnings.simplefilter("ignore", RuntimeWarning)
LINE = "=" * 96


def lognormal(mu, sd):
    z = np.sqrt(np.log1p((sd / mu) ** 2))
    return st.lognorm(s=z, scale=np.exp(np.log(mu) - 0.5 * z * z))


def gumbel(mu, sd):
    b = sd * np.sqrt(6.0) / np.pi
    return st.gumbel_r(loc=mu - 0.5772156649015329 * b, scale=b)


def gamma(mu, cov):
    return st.gamma(a=1.0 / cov ** 2, scale=mu * cov ** 2)


# ===========================================================================================
# Dados do caso (unidades: kN, m; tensões em MPa = MN/m²)
# ===========================================================================================
FCK, FYK, ES = 30.0, 500.0, 210e3
GC, GS, GF = 1.4, 1.15, 1.4
PSI0, PSI1, PSI2, PSI0_W = 0.7, 0.6, 0.4, 0.6         # edifício comercial / de escritórios (NBR 8681)

# Viga V1, biapoiada: 20 x 60 cm, vão 6 m, 2φ20 + 1φ16, estribos φ6,3 c/25 (2 ramos), CAA II (c = 3 cm)
L, BW, HV, DV = 6.0, 0.20, 0.60, 0.55
GK, QK = 18.0, 10.0                                    # kN/m (permanente inclui peso próprio e parede)
AS_V, PHI_V, N_BARS = (2 * np.pi * 0.020 ** 2 + np.pi * 0.016 ** 2) / 4, 0.020, 3
ASW_S = 2 * np.pi * 0.0063 ** 2 / 4 / 0.25             # m²/m
COVER, PHI_T = 0.030, 0.0063
WLIM = 0.30                                            # mm (CAA II)

# Pilar P1 (térreo), 20 x 50 cm, armadura simétrica, d' = 4,5 cm, curto (λ ≈ 21)
BP, HP, DSP = 0.20, 0.50, 0.045
AS_P = (4 * np.pi * 0.020 ** 2 + 2 * np.pi * 0.016 ** 2) / 4
AS_P_TXT = "4φ20 + 2φ16"
NGK, NQK, EG, MWK = 800.0, 300.0, 0.03, 100.0          # kN, kN, m (= e1,min), kN·m

# Variáveis aleatórias: (símbolo, distribuição, descrição). Estatísticas de cargas, materiais e
# erros de modelo de Santiago, Kroetz e Beck (2019), calibração das normas brasileiras. Médias e CoV
# de SKB; as variáveis que SKB modela como normais usam aqui a lognormal de mesmos momentos (sem
# valores negativos de resistência, carga permanente ou erro de modelo).
SKB = "(Santiago, Kroetz e Beck, 2019)"
VARS = [
    ("fc", lognormal(1.22 * FCK, 0.15 * 1.22 * FCK), f"MPa, lognormal; média 1,22·fck, CoV 0,15 (C30) {SKB}"),
    ("fy", lognormal(1.22 * FYK, 0.04 * 1.22 * FYK), f"MPa, lognormal; média 1,22·fyk, CoV 0,04 (CA-50) {SKB}"),
    ("G", lognormal(1.06, 0.12 * 1.06), f"x valor nominal, lognormal; média 1,06, CoV 0,12 {SKB}"),
    ("Q50", gumbel(1.00, 0.40), f"x nominal, Gumbel; máximo em 50 anos, média 1,00, CoV 0,40 {SKB}"),
    ("Qapt", gamma(0.25, 0.55), f"x nominal, gama; ponto arbitrário no tempo, média 0,25, CoV 0,55 {SKB}"),
    ("W50", gumbel(0.90, 0.90 * 0.34), f"x nominal, Gumbel; máximo em 50 anos, média 0,90, CoV 0,34 {SKB}"),
    ("θRm", lognormal(1.02, 0.06 * 1.02), f"erro de modelo da resistência à flexão, lognormal, média 1,02, CoV 0,06 {SKB}"),
    ("θRv", lognormal(1.075, 0.10 * 1.075), f"erro de modelo da resistência ao cortante, lognormal, média 1,075, CoV 0,10 {SKB}"),
    ("θRp", lognormal(1.02, 0.06 * 1.02), "erro de modelo da flexo-compressão, lognormal, média 1,02, CoV 0,06 (adotado igual ao da flexão)"),
    ("θE", lognormal(1.0, 0.10), f"erro de modelo dos esforços solicitantes (ELU), lognormal, média 1,00, CoV 0,10 {SKB}"),
    ("αf", lognormal(1.32, 0.264), "coeficiente de fluência da NBR 6118 (Δξ = 1,32), lognormal, CoV 0,20 (adotado)"),
    ("θδ", lognormal(1.0, 0.10), "erro de modelo da flecha (Branson), lognormal, CoV 0,10 (adotado)"),
    ("θw", lognormal(1.0, 0.30), "erro de modelo da abertura de fissuras, lognormal, CoV 0,30 (adotado)"),
]
IX = {s: i for i, (s, _, _) in enumerate(VARS)}
DISTS = [d for _, d, _ in VARS]
NV = len(VARS)


def sample(n, rng):
    return np.column_stack([d.rvs(n, random_state=rng) for d in DISTS])


def x_from_u(u):
    """Transformação de Rosenblatt (variáveis independentes), precisa nas duas caudas."""
    u = np.atleast_2d(u)
    x = np.empty_like(u)
    for i, d in enumerate(DISTS):
        neg = u[:, i] < 0
        x[neg, i] = d.ppf(special.ndtr(u[neg, i]))
        x[~neg, i] = d.isf(special.ndtr(-u[~neg, i]))
    return x


# ===========================================================================================
# Modelos mecânicos
# ===========================================================================================
def _pos(fc):
    """fc normal: protege a cauda inferior extrema (probabilidade desprezível) de valores ≤ 0."""
    return np.maximum(fc, 1.0)


def fctm(fc):
    return 0.3 * _pos(fc) ** (2.0 / 3.0)


# ---- viga ---------------------------------------------------------------------------------
def beam_MR(fc, fy):
    """Momento resistente (kN·m), bloco retangular 0,8x com 0,85·fc."""
    return 1000 * AS_V * fy * (DV - AS_V * fy / (1.7 * _pos(fc) * BW))


def beam_VR(fc, fy):
    """Cortante resistente (kN), modelo I da NBR 6118 sem coeficientes parciais."""
    return 1000 * (0.6 * 0.7 * fctm(fc) * BW * DV + ASW_S * 0.9 * DV * fy)


def _stage2(alpha_e):
    a, b, c = BW / 2, alpha_e * AS_V, -alpha_e * AS_V * DV
    x = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    return x, BW * x ** 3 / 3 + alpha_e * AS_V * (DV - x) ** 2


def beam_deflection(p, fc):
    """Flecha imediata (m) para carga p (kN/m): Ecs da NBR 6118 e inércia de Branson."""
    fc = _pos(fc)
    ecs = (0.8 + 0.2 * fc / 80) * 5600 * np.sqrt(fc)
    ic = BW * HV ** 3 / 12
    mr = 1.5 * fctm(fc) * ic / (HV / 2)
    ma = p * L ** 2 / 8 / 1000
    _, i2 = _stage2(ES / ecs)
    r3 = np.minimum((mr / ma) ** 3, 1.0)
    ieq = r3 * ic + (1 - r3) * i2
    return 5 / 384 * (p / 1000) * L ** 4 / (ecs * ieq)


A_BAR = COVER + PHI_T + PHI_V / 2
RHO_R = (np.pi * PHI_V ** 2 / 4) / ((A_BAR + (BW - 2 * A_BAR) / (N_BARS - 1) / 2) * (A_BAR + 7.5 * PHI_V))


def beam_crack(p, fc):
    """Abertura característica de fissuras wk (mm), NBR 6118 item 17.3.3.2 (αe = 15, η1 = 2,25)."""
    x2, i2 = _stage2(15.0)
    ss = 15.0 * (p * L ** 2 / 8 / 1000) * (DV - x2) / i2
    k = PHI_V / (12.5 * 2.25) * ss / ES
    return 1000 * k * np.minimum(3 * ss / fctm(fc), 4 / RHO_R + 45)


# ---- pilar --------------------------------------------------------------------------------
def _sec_NM(x, fc, fy, As, k=0.85):
    a = np.minimum(0.8 * x, HP)
    cc = k * fc * BP * a
    s1 = np.clip(ES * 3.5e-3 * (x - DSP) / x, -fy, fy)
    s2 = np.clip(ES * 3.5e-3 * (x - (HP - DSP)) / x, -fy, fy)
    return cc + As / 2 * (s1 + s2), cc * (HP - a) / 2 + As / 2 * (s1 - s2) * (HP / 2 - DSP)


def col_MR(P, fc, fy, As=AS_P, k=0.85, it=55):
    """Momento resistente (kN·m) do pilar para força normal P (kN): compatibilidade de
    deformações, εcu = 3,5‰, bloco retangular. Vetorizado (bissecção na linha neutra)."""
    N = np.asarray(P, float) / 1000
    N, fc, fy = np.broadcast_arrays(N, _pos(np.asarray(fc, float)), np.asarray(fy, float))
    lo, hi = np.full(N.shape, np.log(1e-5 * HP)), np.full(N.shape, np.log(200 * HP))
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        up = _sec_NM(np.exp(mid), fc, fy, As, k)[0] < N
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    M = _sec_NM(np.exp(0.5 * (lo + hi)), fc, fy, As, k)[1]
    nmax = k * fc * BP * HP + As * fy
    return np.where(N >= nmax, 0.0, 1000 * M), 1000 * nmax


def col_h(P, fc, fy, tr, te):
    """Parte de g que depende de P: h(P) = θRp·MR(P) − θE·e·P (kN·m)."""
    mr, nmax = col_MR(P, fc, fy)
    return tr * mr - te * EG * P - np.maximum(P - nmax, 0.0) * HP / 2


def col_Pstar(fc, fy, tr, te, n_grid=25, n_gs=40):
    """P* = argmax h(P) (vetorizado): grade para isolar o máximo e seção áurea."""
    fc, fy, tr, te = (np.asarray(v, float).reshape(-1) for v in (fc, fy, tr, te))
    th = (tr, te)
    nmax = col_MR(0.0, fc, fy)[1]
    grid = np.linspace(0, 1, n_grid)[None, :] * nmax[:, None]
    H = col_h(grid, fc[:, None], fy[:, None], tr[:, None], te[:, None])
    j = np.argmax(H, axis=1)
    r = np.arange(fc.size)
    a, b = grid[r, np.maximum(j - 1, 0)], grid[r, np.minimum(j + 1, n_grid - 1)]
    gr = (np.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    hc, hd = col_h(c, fc, fy, *th), col_h(d, fc, fy, *th)
    for _ in range(n_gs):
        left = hc > hd
        b, a = np.where(left, d, b), np.where(left, a, c)
        c_new, d_new = b - gr * (b - a), a + gr * (b - a)
        hc_new = np.where(left, col_h(c_new, fc, fy, *th), hd)
        hd_new = np.where(left, hc, col_h(d_new, fc, fy, *th))
        c, d, hc, hd = c_new, d_new, hc_new, hd_new
    return 0.5 * (a + b)


# ===========================================================================================
# Estados limites: g(X) com X (m, 13) nas variáveis originais
# ===========================================================================================
def col_P(X):
    return X[:, IX["G"]] * NGK + X[:, IX["Qapt"]] * NQK


def beam_load_uls(X):
    """Carga total de cálculo do ELU da viga com o erro de modelo dos esforços: θE·(G·gk + Q50·qk)."""
    return X[:, IX["θE"]] * (X[:, IX["G"]] * GK + X[:, IX["Q50"]] * QK)


def g_flexao(X):
    return X[:, IX["θRm"]] * beam_MR(X[:, IX["fc"]], X[:, IX["fy"]]) - beam_load_uls(X) * L ** 2 / 8


def g_cortante(X):
    return X[:, IX["θRv"]] * beam_VR(X[:, IX["fc"]], X[:, IX["fy"]]) - beam_load_uls(X) * L / 2


def g_pilar(X):
    te = X[:, IX["θE"]]
    return col_h(col_P(X), X[:, IX["fc"]], X[:, IX["fy"]], X[:, IX["θRp"]], te) - te * X[:, IX["W50"]] * MWK


def _g_pilar_env(X, up):
    fc, fy, tr, te = X[:, IX["fc"]], X[:, IX["fy"]], X[:, IX["θRp"]], X[:, IX["θE"]]
    P, ps = col_P(X), col_Pstar(fc, fy, tr, te)
    Pe = np.minimum(P, ps) if up else np.maximum(P, ps)
    return col_h(Pe, fc, fy, tr, te) - te * X[:, IX["W50"]] * MWK


def g_pilar_up(X):
    return _g_pilar_env(X, True)


def g_pilar_dn(X):
    return _g_pilar_env(X, False)


def g_flecha(X):
    p = X[:, IX["G"]] * GK + X[:, IX["Qapt"]] * QK
    a0 = beam_deflection(p, X[:, IX["fc"]])
    return 1000 * (L / 250 - X[:, IX["θδ"]] * a0 * (1 + X[:, IX["αf"]]))       # mm


def g_fissura(X):
    p = X[:, IX["G"]] * GK + X[:, IX["Qapt"]] * QK
    return WLIM - X[:, IX["θw"]] * beam_crack(p, X[:, IX["fc"]])


# Coordenadas da SPS: (nome, função X -> coluna)
def _c(name):
    return name, (lambda X, i=IX[name]: X[:, i])


C_SULT = ("θE·(G·gk+Q50·qk)", beam_load_uls)
C_SSERV = ("G·gk+Qapt·qk", lambda X: X[:, IX["G"]] * GK + X[:, IX["Qapt"]] * QK)
C_P = ("P", col_P)

# componente: (nome, g, [(coordenada, papel)])   papel: +1 capacidade, -1 solicitação
COMP = {
    "flexao": ("flexão", g_flexao, [(_c("fc"), 1), (_c("fy"), 1), (_c("θRm"), 1), (C_SULT, -1)]),
    "cortante": ("cortante", g_cortante, [(_c("fc"), 1), (_c("fy"), 1), (_c("θRv"), 1), (C_SULT, -1)]),
    "pilar_up": ("pilar g↑", g_pilar_up, [(_c("fc"), 1), (_c("fy"), 1), (_c("θRp"), 1), (_c("θE"), -1),
                                         (C_P, 1), (_c("W50"), -1)]),
    "pilar_dn": ("pilar g↓", g_pilar_dn, [(_c("fc"), 1), (_c("fy"), 1), (_c("θRp"), 1), (_c("θE"), -1),
                                         (C_P, -1), (_c("W50"), -1)]),
    "flecha": ("flecha", g_flecha, [(_c("fc"), 1), (_c("αf"), -1), (_c("θδ"), -1), (C_SSERV, -1)]),
    "fissura": ("fissuras", g_fissura, [(_c("fc"), 1), (_c("θw"), -1), (C_SSERV, -1)]),
}
# estado limite: (rótulo, tipo, g original, componentes da SPS, variáveis de que depende)
LIMIT_STATES = [
    ("Flexão V", "ELU", g_flexao, ["flexao"], ["fc", "fy", "G", "Q50", "θRm", "θE"]),
    ("Cortante V", "ELU", g_cortante, ["cortante"], ["fc", "fy", "G", "Q50", "θRv", "θE"]),
    ("Flexo-comp P", "ELU", g_pilar, ["pilar_up", "pilar_dn"],
     ["fc", "fy", "G", "Qapt", "W50", "θRp", "θE"]),
    ("Flecha", "ELS", g_flecha, ["flecha"], ["fc", "G", "Qapt", "αf", "θδ"]),
    ("A. fissuras", "ELS", g_fissura, ["fissura"], ["fc", "G", "Qapt", "θw"]),
]


# ===========================================================================================
# Dimensionamento pela NBR 6118 (valores de cálculo)
# ===========================================================================================
def dimensionamento():
    fcd, fyd = FCK / GC, FYK / GS
    out = []
    md = GF * (GK + QK) * L ** 2 / 8
    kmd = md / 1000 / (BW * DV ** 2 * 0.85 * fcd)
    xd = (1 - np.sqrt(1 - 2 * kmd)) / 0.8
    as_req = md / 1000 / (fyd * DV * (1 - 0.4 * xd))
    
    out.append("Dimensionamento: ")
    out.append(f"Viga V1 (20 x 60 cm, vão {L:.0f} m, C{FCK:.0f}; gk = {GK:.0f} kN/m, qk = {QK:.0f} kN/m)")
    out.append(f"  flexão  : Md = {md:.1f} kN·m, x/d = {xd:.3f} (≤ 0,45), As,nec = {as_req*1e4:.2f} cm²")
    vd = GF * (GK + QK) * L / 2
    vc = 0.6 * 0.7 * fctm(FCK) / GC * BW * DV * 1000
    vrd2 = 0.27 * (1 - FCK / 250) * fcd * BW * DV * 1000
    asw_calc = max(vd - vc, 0) / 1000 / (0.9 * DV * fyd)
    asw_min = 0.2 * fctm(FCK) / FYK * BW
    out.append(f"  cortante: Vd = {vd:.1f} kN ≤ VRd2 = {vrd2:.0f} kN; Vc = {vc:.1f} kN; Asw/s,nec = {asw_calc*1e4:.2f} cm²/m,"
               f" mín {asw_min*1e4:.2f}")
    a_qp = beam_deflection(GK + PSI2 * QK, FCK) * (1 + 1.32)
    out.append(f"  flecha  : comb quase permanente, a = {a_qp*1000:.1f} mm ≤ L/250 = {L/250*1000:.0f} mm")
    wk = beam_crack(GK + PSI1 * QK, FCK)
    out.append(f"  fissuras: comb frequente, wk = {wk:.3f} mm ≤ {WLIM:.2f} mm (CAA II); ρr = {RHO_R:.4f}")
    out.append(f"Pilar P1 (20 x 50 cm, C{FCK:.0f}, CA-{FYK/10:.0f}; Ngk = {NGK:.0f} kN, Nqk = {NQK:.0f} kN,"
               f" Mwk = {MWK:.0f} kN·m, e = e1,min = {EG*100:.1f} cm)")
    combos = [("C1 vento principal, γg = 1,4", GF * NGK + GF * PSI0 * NQK, GF),
              ("C2 uso principal", GF * (NGK + NQK), GF * PSI0_W),
              ("C3 permanente favorável, γg = 1,0", NGK, GF)]
    for nm, nd, gw in combos:
        mdp = EG * nd + gw * MWK
        f = lambda As: float(col_MR(nd, fcd, fyd, As)[0]) - mdp
        asr = optimize.brentq(f, 1e-7, 0.05)
        out.append(f"  {nm:<34}: Nd = {nd:6.0f} kN (ν = {nd/1000/(BP*HP*fcd):.2f}), Md = {mdp:5.1f} kN·m,"
                   f" As,nec = {asr*1e4:5.2f} cm²")
    out.append(f"  -> {AS_P_TXT} = {AS_P*1e4:.2f} cm² (ρ = {AS_P/(BP*HP)*100:.2f}%)")
    return "\n".join(out)


# ===========================================================================================
# FORM (iHL-RF) e sistema em série de 1ª ordem
# ===========================================================================================
def form(g, names, tol=1e-6, max_it=100, h=1e-5):
    """iHL-RF no espaço normal padrão; gradiente por diferenças finitas só nas variáveis
    de que g depende. Retorna beta, alpha (NV,), chamadas de g."""
    act = [IX[n] for n in names]
    calls = 0

    def G(u):
        nonlocal calls
        calls += u.shape[0]
        return g(x_from_u(u))

    def grad(u, g0):
        U = np.repeat(u[None, :], len(act), axis=0)
        U[np.arange(len(act)), act] += h
        dg = np.zeros(NV)
        dg[act] = (G(U) - g0) / h
        return dg

    u = np.zeros(NV)
    g0 = G(u[None])[0]
    scale = abs(g0) if g0 != 0 else 1.0
    gu = g0
    for _ in range(max_it):
        dg = grad(u, gu)
        nrm2 = dg @ dg
        d = (dg @ u - gu) / nrm2 * dg - u
        c = 2 * np.linalg.norm(u) / np.sqrt(nrm2) + 10
        m0 = 0.5 * u @ u + c * abs(gu)
        lam = 1.0
        while True:
            un = u + lam * d
            gn = G(un[None])[0]
            if 0.5 * un @ un + c * abs(gn) < m0 or lam < 1e-4:
                break
            lam *= 0.5
        done = np.linalg.norm(un - u) < tol * max(1.0, np.linalg.norm(u)) and abs(gn) < tol * scale
        u, gu = un, gn
        if done:
            break
    dg = grad(u, gu)
    alpha = -dg / np.linalg.norm(dg)
    beta = float(np.sign(g0) * np.linalg.norm(u))
    return beta, alpha, calls


def series_form(betas, alphas):
    """Pf de sistema em série de 1ª ordem: 1 − Φm(β; ρ) = P(∪ {Ui > βi}), ρij = αi·αj.
    Por inclusão–exclusão: cada termo é uma cauda conjunta pequena, calculada com tolerância
    absoluta fina e semente fixa (1 − Φm direto perde precisão quando Φm ≈ 1)."""
    b = np.asarray(betas, float)
    A = np.asarray(alphas, float)
    keep = b < 8.0
    b, A = b[keep], A[keep]
    R = A @ A.T + 1e-10 * np.eye(len(b))
    pf = 0.0
    for k in range(1, len(b) + 1):
        for S in map(list, itertools.combinations(range(len(b)), k)):
            if k == 1:
                p = special.ndtr(-b[S[0]])
            else:
                p = st.multivariate_normal(np.zeros(k), R[np.ix_(S, S)], seed=1,
                                           abseps=1e-14, releps=1e-8).cdf(-b[S])
            pf += (-1) ** (k + 1) * p
    return float(pf)


# ===========================================================================================
# SPS na amostra comum
# ===========================================================================================
def run_sps(key, X, roles=None):
    """SPS de um componente na amostra X. Retorna (máscara de falha (N,), resultado)."""
    _, g, coords = COMP[key]
    Z = np.column_stack([f(X) for (_, f), _ in coords])
    dirs = roles if roles is not None else [r for _, r in coords]
    res = sps_core(Z, dirs, lambda idx: g(X[idx]))
    mask = np.zeros(X.shape[0], dtype=bool)
    mask[res.idx[res.fail]] = True
    return mask, res, Z


def roles_at_median(g, coords, X):
    """Papéis pelo sinal de dg/dz na mediana da amostra (diferença finita na coordenada)."""
    xm = np.median(X, axis=0)[None, :]
    g0 = g(xm)[0]
    roles = []
    for (name, f), _ in coords:
        z0 = f(xm)[0]
        xp = xm.copy()
        if name == "P":                                   # P = G·Ngk + Qapt·Nqk: perturba G
            xp[0, IX["G"]] += 1e-3 * z0 / NGK
        elif "G·gk" in name:
            xp[0, IX["G"]] += 1e-3 * z0 / GK
        else:
            xp[0, IX[name]] += 1e-3 * abs(z0)
        roles.append(int(np.sign(g(xp)[0] - g0)))
    return roles


def dgdz_coords(g, coords, X):
    """dg/dz por diferença finita nas coordenadas da SPS (para a direção 0 do sps_core).
    P = G·Ngk + Qapt·Nqk e as cargas totais são perturbadas por G; as demais, diretamente."""
    def dgdz(idx, cols, g0):
        Xi = X[idx]
        D = np.empty((idx.size, len(cols)))
        for c, j in enumerate(cols):
            (name, f), _ = coords[j]
            z0 = f(Xi)
            dz = 1e-4 * np.maximum(np.abs(z0), 1e-9)
            Xp = Xi.copy()
            if name == "P":
                Xp[:, IX["G"]] += dz / NGK
            elif "G·gk" in name:
                Xp[:, IX["G"]] += dz / GK / (Xi[:, IX["θE"]] if name.startswith("θE") else 1.0)
            else:
                Xp[:, IX[name]] += dz
            D[:, c] = (g(Xp) - g0) / dz
        return D
    return dgdz


def violations_in_P(g, X, idx, fail, role):
    """Diagnóstico: pontos SEGUROS avaliados com dg/dP de sinal contrário ao papel de P."""
    safe = idx[~fail]
    if safe.size == 0:
        return 0, 0
    Xs = X[safe]
    Xp = Xs.copy()
    Xp[:, IX["G"]] += 1.0 / NGK                          # ΔP = 1 kN
    dg = g(Xp) - g(Xs)
    return int(np.count_nonzero(dg * role < 0)), safe.size


# ===========================================================================================
# Monte Carlo de referência (amostra independente, em blocos)
# ===========================================================================================
def branch_split(Xf):
    """Falhas do pilar no ramo em que P é favorável (P ≤ P*) e no desfavorável (P > P*)."""
    if Xf.shape[0] == 0:
        return np.zeros(2, dtype=int)
    P = col_P(Xf)
    ps = col_Pstar(Xf[:, IX["fc"]], Xf[:, IX["fy"]], Xf[:, IX["θRp"]], Xf[:, IX["θE"]])
    return np.array([np.sum(P <= ps), np.sum(P > ps)], dtype=int)


def mc_reference(n_total, seed, kind, chunk=1_000_000):
    """MC bruto em blocos. Retorna nf por estado limite, nf do sistema e a divisão das
    falhas do pilar entre os ramos de P."""
    rng = np.random.default_rng(seed)
    keys = [i for i, ls in enumerate(LIMIT_STATES) if ls[1] == kind]
    nf = {i: 0 for i in keys}
    nf_sys, done, split = 0, 0, np.zeros(2, dtype=int)
    while done < n_total:
        m = min(chunk, n_total - done)
        X = sample(m, rng)
        any_fail = np.zeros(m, dtype=bool)
        for i in keys:
            f = LIMIT_STATES[i][2](X) <= 0
            nf[i] += int(f.sum())
            any_fail |= f
            if LIMIT_STATES[i][2] is g_pilar:
                split += branch_split(X[f])
        nf_sys += int(any_fail.sum())
        done += m
    return nf, nf_sys, split


def beta_str(nf, n, w=8):
    """beta = −Φ⁻¹(nf/N); sem falhas, informa só o limite inferior β(1/N)."""
    if nf <= 0:
        return f"{'>' + format(float(beta_from_pf(1.0 / n)), '.2f'):>{w}}"
    return f"{float(beta_from_pf(nf / n)):{w}.3f}"


def ci_beta(nf, n):
    """Intervalo de 95% de beta pelo MC (limites exatos de Poisson para a contagem)."""
    lo = 0.5 * st.chi2.ppf(0.025, 2 * nf) if nf > 0 else 0.0
    hi = 0.5 * st.chi2.ppf(0.975, 2 * (nf + 1))
    b_hi = "inf" if lo <= 0 else f"{float(beta_from_pf(lo / n)):.2f}"
    return f"[{float(beta_from_pf(hi / n)):.2f}; {b_hi}]"


# ===========================================================================================


if __name__ == "__main__":

    n_sps = int(float(sys.argv[1])) if len(sys.argv) > 1 else 1_000_000
    n_ref = int(float(sys.argv[2])) if len(sys.argv) > 2 else 1_000_000
    n_sps_els, n_ref_els = max(n_sps // 10, 10_000), max(n_ref // 10, 100_000)
    t_all = time.time()

    print(LINE)
    print("CASO PRÁTICO DE CONCRETO ARMADO: SPS x MC x FORM (NBR 6118)")
    print(LINE)
    print(dimensionamento())
    print("\nVariáveis aleatórias")
    for s, _, desc in VARS:
        print(f"  {s:<5} {desc}")

    # ---------------- referências
    t = time.time()
    ref_elu = mc_reference(n_ref, 2024, "ELU")
    ref_els = mc_reference(n_ref_els, 2025, "ELS")
    t_ref = time.time() - t

    # ---------------- FORM
    form_res = {}
    for i, (lab, kind, g, _, names) in enumerate(LIMIT_STATES):
        form_res[i] = form(g, names)

    # ---------------- SPS (amostra comum por tipo) + MC bruto na mesma amostra
    rng = np.random.default_rng(7)
    X = {"ELU": sample(n_sps, rng), "ELS": sample(n_sps_els, rng)}
    sps_mask, sps_calls, sps_info, mc_same = {}, {}, {}, {}
    for i, (lab, kind, g, comps, _) in enumerate(LIMIT_STATES):
        Xk = X[kind]
        mask = np.zeros(Xk.shape[0], dtype=bool)
        calls, layers, t = 0, [], time.time()
        for key in comps:
            m, r, _ = run_sps(key, Xk)
            mask |= m
            calls += r.n_calls
            layers.append(r.n_layers)
        sps_mask[i], sps_calls[i] = mask, calls
        sps_info[i] = (layers, time.time() - t, len(COMP[comps[0]][2]))
        mc_same[i] = g(Xk) <= 0

    # ---------------- tabela por verificação
    print("\n" + LINE)
    print("RESULTADOS POR VERIFICAÇÃO")
    print(LINE)
    print(f"N da SPS: ELU {n_sps:.0e}, ELS {n_sps_els:.0e}.  MC de referência: ELU {n_ref:.0e}, ELS {n_ref_els:.0e}"
          f" ({t_ref:.0f} s)")
    hdr = (f"{'verificação':<30} {'':>3} {'β MC ref':>8} {'IC 95%':>14} {'β FORM':>7} {'ch.':>4} "
           f"{'β SPS':>7} {'nf SPS':>7} {'nf MC*':>7} {'chamadas':>9} {'% de N':>7} {'dim':>4} {'tempo':>6}")
    print(hdr)
    for i, (lab, kind, g, comps, _) in enumerate(LIMIT_STATES):
        nr, nref = (ref_elu[0][i], n_ref) if kind == "ELU" else (ref_els[0][i], n_ref_els)
        n = X[kind].shape[0]
        nf_s, nf_m = int(sps_mask[i].sum()), int(mc_same[i].sum())
        bf, _, cf = form_res[i]
        layers, dt, dim = sps_info[i]
        print(f"{lab:<30} {kind:>3} {beta_str(nr, nref)} {ci_beta(nr, nref):>14} {bf:7.3f} {cf:>4} "
              f"{beta_str(nf_s, n, 7)} {nf_s:>7} {nf_m:>7} {sps_calls[i]:>9} {100*sps_calls[i]/n:6.2f}% "
              f"{dim:>4} {dt:5.0f}s" + ("" if nf_s == nf_m else "  <- DIFERE"))
    print("nf MC*: Monte Carlo bruto na MESMA amostra da SPS (todas as N chamadas).")
    print("dim: coordenadas da SPS (as cargas entram pela carga total ou pela força normal).")

    # ---------------- sistemas
    print("\n" + LINE)
    print("SISTEMAS EM SÉRIE (falha se qualquer verificação falha)")
    print(LINE)
    print(f"{'sistema':<30} {'β MC ref':>8} {'IC 95%':>14} {'β FORM':>7} {'β SPS':>7} {'nf SPS':>7} {'nf MC*':>7}"
          f" {'chamadas':>9} {'% de N':>7}")
    for kind, ref in (("ELU", ref_elu), ("ELS", ref_els)):
        idx = [i for i, ls in enumerate(LIMIT_STATES) if ls[1] == kind]
        n = X[kind].shape[0]
        nref = n_ref if kind == "ELU" else n_ref_els
        m_sps = np.logical_or.reduce([sps_mask[i] for i in idx])
        m_mc = np.logical_or.reduce([mc_same[i] for i in idx])
        calls = sum(sps_calls[i] for i in idx)
        pf_form = series_form([form_res[i][0] for i in idx], [form_res[i][1] for i in idx])
        print(f"{'Sistema ' + kind:<30} {beta_str(ref[1], nref)} {ci_beta(ref[1], nref):>14} "
              f"{float(beta_from_pf(pf_form)):7.3f} {beta_str(int(m_sps.sum()), n, 7)} {int(m_sps.sum()):>7} "
              f"{int(m_mc.sum()):>7} {calls:>9} {100*calls/n:6.2f}%")
    print("FORM do sistema: 1 − Φm(β; ρ), ρij = αi·αj (um ponto de projeto por verificação).")

    # ---------------- pilar: papéis das variáveis
    print("\n" + LINE)
    print("PILAR: EFEITO DOS PAPÉIS DAS VARIÁVEIS (mesma amostra da SPS do ELU)")
    print(LINE)
    Xe = X["ELU"]
    i_p = 2
    nf_true = int(mc_same[i_p].sum())
    _, g_up, coords_up = COMP["pilar_up"]
    base = [(c, r) for c, r in coords_up]
    jP = [c[0] for c, _ in base].index("P")
    roles_phys = [r for _, r in base]
    roles_phys[jP] = -1                                 # P tratada como solicitação (papel físico)
    roles_med = roles_at_median(g_pilar, base, Xe)
    up, dn = branch_split(Xe[mc_same[i_p]])
    ru, rd = ref_elu[2]
    print("falhas do pilar no ramo em que P é favorável (P ≤ P*) e no desfavorável (P > P*):")
    print(f"  amostra da SPS (N = {Xe.shape[0]:.0e}): {up} e {dn};  MC de referência (N = {n_ref:.0e}): {ru} e {rd}"
          f" ({100 * rd / max(ru + rd, 1):.0f}% no ramo desfavorável)")
    print(f"  P médio = {col_P(Xe).mean():.0f} kN")
    Z = np.column_stack([f(Xe) for (_, f), _ in base])
    print(f"{'variante (mesma amostra)':<58} {'nf':>5} {'perdidas':>9} {'chamadas':>9} {'diagnóstico':>12}")
    print(f"{'MC bruto':<58} {nf_true:>5} {'-':>9} {Xe.shape[0]:>9} {'-':>12}")
    for nm, roles in (("SPS em g com P como solicitação (papel físico)", roles_phys),
                      (f"SPS em g com papéis do gradiente na mediana {roles_med}", roles_med)):
        r = sps_core(Z, roles, lambda idx: g_pilar(Xe[idx]))
        nv, ns = violations_in_P(g_pilar, Xe, r.idx, r.fail, roles[jP])
        print(f"{nm:<58} {r.nf:>5} {nf_true - r.nf:>9} {r.n_calls:>9} {f'{nv}/{ns}':>12}")
    roles0 = list(roles_phys)
    roles0[jP] = 0                                      # direção 0: sinal de P detectado na 1ª frente
    r0 = sps_core(Z, roles0, lambda idx: g_pilar(Xe[idx]), dgdz=dgdz_coords(g_pilar, base, Xe))
    a0 = r0.auto_dirs[0]
    sinal = "ambígua: 2 rodadas" if a0["ambiguous"] else f"sinal {a0['sign']:+d}"
    nm = f"SPS em g com P de direção 0 ({sinal}; {a0['n_pos']}+/{a0['n_neg']}- em {a0['n_points']})"
    print(f"{nm:<58} {r0.nf:>5} {nf_true - r0.nf:>9} {r0.n_calls:>9} {'-':>12}")
    print(f"{'SPS com a decomposição g↑ ∪ g↓':<58} {int(sps_mask[i_p].sum()):>5} "
          f"{nf_true - int(sps_mask[i_p].sum()):>9} {sps_calls[i_p]:>9} {'-':>12}")
    print("direção 0: frente de Pareto sem P, dg/dP nesses pontos; sinais iguais -> esse sinal, mistos -> rodadas"
          " com P = +1 e −1 (g em cache) e união das falhas. Chamadas incluem as derivadas.")
    print("diagnóstico: pontos seguros avaliados com dg/dP de sinal contrário ao papel atribuído a P"
          " (1 chamada a mais por ponto).")
    print("Sem a decomposição, a hipótese de monotonicidade é violada (diagnóstico) e a contagem só é exata"
          " se nenhum ponto seguro dominar um ponto em falha; com ela, a igualdade ao MC vale por construção.")
    bf, af, _ = form_res[i_p]
    pf_ref = ref_elu[0][i_p] / n_ref
    print(f"FORM em g: β = {bf:.3f} (Pf = {special.ndtr(-bf):.2e}, {100 * (special.ndtr(-bf) / pf_ref - 1):+.0f}% em"
          f" relação ao MC de referência); α(G) = {af[IX['G']]:+.3f}, α(Qapt) = {af[IX['Qapt']]:+.3f},"
          f" α(W50) = {af[IX['W50']]:+.3f}: um único ponto de projeto, no ramo em que P é favorável.")
    print(f"\ntempo total: {time.time() - t_all:.0f} s")

