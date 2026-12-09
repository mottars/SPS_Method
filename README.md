# SPS Method — Successive Pareto Simulation

Estimativa de probabilidade de falha por **Successive Pareto Simulation (SPS)**, gradiente da Pf por
**primeiro cruzamento** e **RBDO desacoplado** com camadas de Pareto fixas.

## Método

- **SPS**: uma única amostra (sem reamostragem). A cada iteração extrai-se a frente de Pareto dos piores
  casos (capacidades mínimas, solicitações máximas) e avalia-se g só nesses pontos. Ponto seguro remove a si
  e aos pontos que domina; ponto em falha remove só a si. `pf = nf / N`.
  Sob monotonicidade de g nas variáveis, o resultado é idêntico ao Monte Carlo bruto na mesma amostra.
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
| `ro_sps.py` | otimização de risco (RO) com SPS: min C0 + Σ Ci·Pf,i com região de confiança |
| `validacao_ro_carlon.py` / `validacao_ro_carlon_saida.txt` | exemplos 2 e 3 de Carlon et al. (2022, RESS 223:108512) |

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

## Otimização de risco: exemplos de Carlon et al. (2022)

| Exemplo | Referência MC | SPS-RO | Chamadas de g |
|---|---|---|---|
| 2 — viga em balanço, N = 1e5 | f* = 26,035 | +0,15% (máx +0,44%) | ~27 mil |
| 2 — viga em balanço, N = 1e6 | f* = 26,035 | +0,006% (máx +0,03%) | ~123 mil |
| 3 — viga corroída (carga como VA), N = 1e5 | f* = 2,4021 | +0,03% (máx +0,10%) | ~22 mil |

No exemplo 3 a carga é uma variável aleatória fixa no tempo, não o processo do artigo; o ótimo
(0,2; 0,232) difere do publicado (0,2; 0,238) por isso.

## Limitação

O SPS exige g monotônica nas variáveis aleatórias na região da amostra. Na variante σ = 0,6 do benchmark,
g2 não é monotônica na cauda e o SPS perde 0,6% (N = 10⁵) a 15% (N = 10⁶) das falhas. O atributo
`mono_violations` sinaliza pontos seguros avaliados com derivada contrária ao papel assumido.

```bash
pip install -r requirements.txt
python validacao_sps.py
```
