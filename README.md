# SPS Method — Successive Pareto Simulation

Estimativa de probabilidade de falha por **Successive Pareto Simulation (SPS)**, gradiente da Pf por
**primeiro cruzamento** e **RBDO desacoplado** com camadas de Pareto fixas.

## Método

- **SPS**: uma única amostra (sem reamostragem). A cada iteração extrai-se a frente de Pareto dos piores
  casos (capacidades mínimas, solicitações máximas) e avalia-se g só nesses pontos. Ponto seguro remove a si
  e aos pontos que domina; ponto em falha remove só a si. `pf = nf / N`.
  Sob monotonicidade de g nas variáveis, o resultado é idêntico ao Monte Carlo bruto na mesma amostra.
- **Direção 0 (variável de papel desconhecido)**: com papel `0` (ou `'auto'`) a variável não precisa ser
  classificada. Extrai-se a frente de Pareto da amostra desconsiderando essas variáveis (esses pontos estão na
  1ª frente para qualquer sinal delas) e calcula-se dg/dx nesses pontos (1 chamada por ponto e variável). Se
  todas as derivadas têm o mesmo sinal, adota-se esse papel; se os sinais são mistos, roda-se o SPS com os dois
  papéis na mesma amostra, com g em cache, e a falha é a união. `None`/`'none'` continua significando variável
  ignorada. No `sps_core`, a direção 0 só é ativada quando se passa `dgdz`; sem ele, nada muda.
- **Gradiente**: g' por diferenças finitas em cada ponto avaliado; `dx_j = -g_j / g'_j` é o deslocamento em
  que o ponto entra ou sai da falha. Formulação original: `dPf/dx = (1/N)/dx_min` (`k=1, side='forward'`).
  Padrão: k-ésimo cruzamento em janela bilateral, `(k-1)/(c·N·dx_(k))`, sem viés e com CoV ≈ 1/sqrt(k-2).
- **RBDO desacoplado**: SPS no projeto atual → camadas fixas E com g e g' por ponto → otimização (SLP) usando
  só E, com `g_j + g'_j·Δd` → novo SPS. Região de confiança, SPS truncado para projetos claramente inviáveis e
  rejeição de passo.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `sps_rbdo.py` | biblioteca: `sps`, `sps_core`, `crossing_gradient`, `RandomVariable`, `Constraint`, `SPSRBDO` |
| `validacao_sps.py` | validação: R–S analítico e benchmark de 3 restrições (σ = 0,3, β_t = 3) |
| `validacao_saida.txt` | saída da validação |
| `main_sps.py` | teste do SPS puro contra Monte Carlo bruto na mesma amostra |
| `rbdo_simulacao.py` | RBDO por simulação com amostra fixa: SAA + função escore e buffered failure probability |
| `comparacao_rbdo.py` / `comparacao_saida.txt` | comparação dos três métodos com mesmo N e mesma amostra |
| `main_concreto_armado.py` / `concreto_saida.txt` | caso prático de concreto armado (NBR 6118): viga e pilar, ELU, ELS e sistemas em série; SPS x MC x FORM |

## Uso

```python
import scipy.stats as st
from sps_rbdo import sps, RandomVariable, Constraint, SPSRBDO

r = sps(lambda X: X[:, 0] - X[:, 1], 100_000,
        [(st.norm(7.24, 1), 'capacity'), (st.norm(3, 1), 'load')], seed=1)
print(r.pf, r.grad)

rvs = [RandomVariable('normal', std=0.3, mean_dv=0), RandomVariable('normal', std=0.3, mean_dv=1)]
cons = [Constraint(lambda X, d: X[:, 0]**2 * X[:, 1] / 20 - 1, beta_t=3.0)]
res = SPSRBDO(lambda d: d.sum(), rvs, cons, bounds=[(0, 10)] * 2).run([5.0, 5.0])
print(res.summary())
```

## Resultados da validação

| Teste | Referência | SPS |
|---|---|---|
| nf na mesma amostra (N = 10⁵ e 10⁶) | MC bruto | idêntico, ~600× menos chamadas de g |
| dPf/dμ, R–S, β = 3, N = 10⁵ | analítico | média 0,99, CoV 0,23 (k=1: média 12×) |
| RBDO R–S | μR* = 7,2426 | 7,21–7,29 |
| Benchmark 3 restrições | MC exato f* = 6,7306 | 6,7294 ± 0,0081, ~7.200 chamadas |

## Comparação com outros RBDO por simulação (N = 10⁵, 5 sementes)

| Benchmark de 3 restrições | f* | β1 / β2 reais | chamadas de g |
|---|---|---|---|
| SPS-RBDO | 6,7271 ± 0,0094 | 2,99 / 3,01 | 7.905 |
| SAA + função escore | 6,7276 ± 0,0097 | 2,99 / 3,01 | 2.580.000 |
| buffered Pf | 6,8797 ± 0,0131 | 3,27 / 3,29 | 1.504.050 |

Referência: MC exato f* = 6,7306. SPS e SAA-escore chegam ao mesmo ótimo amostral; o SPS usa ~330× menos chamadas.

## Caso prático de concreto armado (NBR 6118)

`main_concreto_armado.py` aplica o SPS às verificações de projeto de uma viga biapoiada (20 x 60 cm, vão de 6 m,
C30, 2φ20 + 1φ16, estribos mínimos) e de um pilar de pórtico (20 x 50 cm, 4φ20 + 2φ16, vento como ação principal)
de um edifício de escritórios, dimensionados pela NBR 6118 com as combinações da NBR 8681. São 13 variáveis
aleatórias; as estatísticas de cargas, materiais e erros de modelo são as da calibração das normas brasileiras de
Santiago, Kroetz e Beck (2019, Revista IBRACON, doi:10.1590/S1983-41952019000600004). As do ELS (fluência e erros de
modelo da flecha e da fissuração) foram adotadas.

| Verificação | β MC (referência) | β FORM | β SPS | nf SPS = nf MC* | avaliações da SPS |
|---|---|---|---|---|---|
| Flexão da viga (ELU) | 3,322 | 3,356 | 3,322 | 447 = 447 | 1.332 (0,13%) |
| Cortante da viga (ELU) | 4,265 | 4,367 | 4,417 | 5 = 5 | 538 (0,05%) |
| Flexo-compressão do pilar (ELU) | 3,834 | 3,873 | 3,970 | 36 = 36 | 12.215 (1,22%) |
| **Sistema ELU** | **3,285** | **3,321** | **3,300** | **483 = 483** | **14.085 (1,41%)** |
| Flecha L/250 (ELS) | 1,378 | 1,423 | 1,377 | 8.419 = 8.419 | 13.056 (13,1%) |
| Abertura de fissuras 0,3 mm (ELS) | 1,710 | 1,664 | 1,706 | 4.401 = 4.401 | 4.952 (5,0%) |
| **Sistema ELS** | **1,189** | **1,195** | **1,187** | **11.763 = 11.763** | **18.008 (18,0%)** |

Variáveis que Santiago, Kroetz e Beck (2019) modelam como normais (fc, fy, G e erros de modelo da resistência) usam
aqui a lognormal com a mesma média e o mesmo CoV, para não haver valores negativos. MC de referência: amostra
independente com N = 10⁶ (ELU) e 10⁵ (ELS), o padrão atual; para tabelas de artigo, use 10⁷. SPS: N = 10⁶ (ELU) e
10⁵ (ELS); nf MC* é o MC bruto na mesma amostra da SPS. A diferença entre β SPS e β MC é o erro amostral (no pilar,
36 falhas, CoV de 17% na Pf). FORM do sistema: 1 − Φm(β; ρ), ρij = αi·αj.

- **Coordenadas da SPS.** As cargas G e Q entram em g só pela carga total (viga) ou pela força normal P (pilar).
  Essas combinações lineares baratas viram uma coordenada; o modelo de resistência nunca é agregado.
- **Sistemas.** Cada verificação roda com seus próprios papéis, e a falha do sistema é a união, ponto a ponto, na
  mesma amostra. O resultado é o do MC, sem a aproximação pela normal multivariada do FORM.
- **Pilar não monotônico.** Abaixo do ponto de balanceamento a força normal aumenta o momento resistente (carga
  permanente favorável, a razão da combinação com γg = 1,0 da NBR 6118); acima dele, diminui. No MC de referência,
  90% das falhas estão no ramo em que P é favorável e 10% no outro (com variáveis normais e N = 10⁷: 76% e 24%). Com h(P) = θRp·MR(P) − θE·e·P unimodal e
  P* = argmax h, `g = min(g↑, g↓)`, com `g↑ = h(min(P, P*)) − θE·W·Mwk` (P favorável) e
  `g↓ = h(max(P, P*)) − θE·W·Mwk` (P desfavorável). Cada envoltória é monotônica, e a falha é um sistema em série de
  duas funções monotônicas, análogo às duas combinações da norma. A SPS de cada uma dá a igualdade ao MC por
  construção, com o dobro de avaliações.
- **Direção 0 em P.** Sem decompor g, com P de papel 0: na frente sem P (2.152 pontos), dg/dP foi positiva em
  1.469 e negativa em 683, então P é ambígua e o SPS roda com P favorável e desfavorável (g em cache). Resultado:
  36 = 36 falhas com 12.121 chamadas, o mesmo custo da decomposição, sem precisar escrever g↑ e g↓.
- **Sem a decomposição**, tratando P como solicitação ou com os papéis do gradiente na mediana, o diagnóstico de
  monotonicidade sinalizou 3.354 e 951 pontos seguros avaliados com dg/dP contrário ao papel. Nesta amostra
  nenhuma falha foi perdida, porque a falha é governada pelo vento e nenhum ponto seguro dominou um ponto em falha;
  sem a decomposição, porém, não há garantia.
- **FORM no pilar.** Com um único ponto de projeto, no ramo em que P é favorável, a Pf do FORM ficou 15% abaixo da
  do MC (27% com variáveis normais e N = 10⁷), compatível com as falhas do outro ramo.

```bash
python main_concreto_armado.py             # N = 1e6 e MC de referência 1e6 (cerca de 18 min)
python main_concreto_armado.py 1e6 1e7     # MC de referência 1e7, para tabelas
python main_concreto_armado.py 1e5 1e6     # teste rápido
```

## Limitação

O SPS exige g monotônica nas variáveis aleatórias na região da amostra. Na variante σ = 0,6 do benchmark,
g2 não é monotônica na cauda e o SPS perde 0,6% (N = 10⁵) a 15% (N = 10⁶) das falhas. O atributo
`mono_violations` sinaliza pontos seguros avaliados com derivada contrária ao papel assumido. Quando g é unimodal
numa coordenada, como no pilar do caso de concreto armado, a decomposição em envoltórias monotônicas
(`g = min(g↑, g↓)`) restabelece a igualdade ao MC. Sem decompor g, a direção 0 detecta o papel ambíguo e roda o
SPS com os dois sinais, com o mesmo custo.

```bash
pip install -r requirements.txt
python validacao_sps.py
```
