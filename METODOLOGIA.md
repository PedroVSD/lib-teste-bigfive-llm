# Metodologia

Fundamentação teórica e definições das medidas usadas pela lib. Para instalação e uso, veja o [README](README.md).

---

## 1. Big Five — indução de persona

A persona segue os cinco fatores de Goldberg (1992):

| Goldberg (1992) | Na lib | Correspondência |
|---|---|---|
| I. Surgency | Extraversion | direta |
| II. Agreeableness | Agreeableness | direta |
| III. Conscientiousness | Conscientiousness | direta |
| IV. Emotional Stability | Emotional Stability | direta (polo alto = estável) |
| V. Intellect | Openness | funcional; o conceito enfatizado é diferente |

Cada dimensão é **bipolar**: `positive` injeta os descritores do polo alto, `negative` os do polo baixo e `none` não injeta nada. Os descritores são frases curtas em primeira pessoa no estilo IPIP (`persona/big5_persona.py`, `_GUIDANCE`) e entram no bloco `Personality Profile` do system prompt.

> Migração: `neuroticism: positive` (instável) → `emotional_stability: negative`.

**Limitação conhecida:** os descritores de Openness negativa ("poorly informed", "poor vocabulary", "illogical thoughts") vêm do fator Intellect. Na prática, o modelo representa pouca inteligência, não rigidez nem convencionalismo, e isso também contamina outras dimensões no BFI.

### Verificação da indução (BFI-44)

Antes da negociação, cada agente, já com a persona, responde o BFI-44 (escala 1–5). Os itens reversos são pontuados como `6 − resposta`, e o escore de cada dimensão é a média dos seus itens. O BFI mede se a persona foi absorvida no autorrelato. O juiz mede se ela aparece no comportamento. As duas coisas podem divergir: por exemplo, Openness positiva com BFI 5,00 e 0% de ocorrência no comportamento.

### Táticas

As táticas usam a mesma rubrica para induzir e para observar (`NEGOTIATION_META`). Hoje só `anchoring` é **induzida**: com `enabled`, o bloco `Negotiation Tactics` entra no prompt; com `disabled`, nada é injetado e o prompt fica idêntico ao de um agente sem táticas. As outras táticas são apenas **observadas**.

| Métrica | Código | PRESENT ↔ ABSENT |
|---|---|---|
| Firmeza na oferta inicial (anchoring) | `ANC` | âncora extrema defendida antes de conceder ↔ cede rápido |
| Concessões condicionais | `CON` | trocas estritas "se X, então Y" ↔ concessão unilateral |
| Criação de valor | `VAL` | adiciona variáveis (win-win) ↔ disputa só o preço (soma zero) |
| Justificação por fatos | `JUS` | dados e benchmarks ↔ desejo subjetivo |
| Clareza | `CLA` | estruturado, aritmética correta ↔ confuso |
| Aversão à perda | `LSS` | luta por item já garantido ↔ foca o pacote total |

---

## 2. LLM-como-juiz

As métricas comportamentais são **categóricas** por turno: `PRESENT` (comportamento presente), `ABSENT` (havia oportunidade, mas o comportamento não apareceu) ou `NOT_APPLICABLE` (sem oportunidade no turno). Cada rótulo vem com uma evidência textual curta.

- **Unidade:** a resposta completa de cada agente no seu turno.
- **Chamadas:** uma por rodada (2 turnos) e por juiz, cobrindo todas as métricas. Os dois turnos da rodada servem de contexto um para o outro; não há resumo nem histórico reenviado.
- **Rubrica:** as âncoras `present`/`absent` de cada métrica (`BIG5_META`, `NEGOTIATION_META`) são enviadas no prompt, para reduzir a subjetividade.
- **Saída:** JSON `{"turn_evaluations": [{"turn_index": i, "evaluations": {metric: {result, evidence}}}]}`.
- **Falha:** se a chamada falha, a observação vira `NOT_APPLICABLE` com evidência `[Evaluation failed: ...]` e sai do denominador.

### Agregação

```
occurrence_rate = PRESENT / (PRESENT + ABSENT)        # NOT_APPLICABLE ignorado
```

Exemplo: `65% (13/20; 5 NA)`. Alinhamento com o induzido: `positive`/`enabled` → esperado `PRESENT`, compatível se `≥ 50%`; `negative` → esperado `ABSENT`, compatível se `ABSENT ≥ 50%`.

### Concordância entre juízes (IRR)

Com `second_judge`, os dois juízes avaliam a mesma rodada de forma independente. O rótulo reportado é sempre o do **juiz principal**. O segundo juiz só define a `confidence` de cada observação:

| Situação | `confidence` |
|---|---|
| rótulos iguais | 1.0 |
| um deles `NOT_APPLICABLE` | 0.5 |
| `PRESENT` vs `ABSENT` | 0.0 |

Nas runs de teste, a discordância ficou em torno de 10–20% das observações, concentrada em conscientiousness, extraversion e anchoring. Para a análise agregada, considere filtrar por `confidence = 1.0` ou reportar a concordância por dimensão.

**O juiz precisa ser o mesmo em todas as runs.** Trocar o modelo-juiz invalida a comparação das porcentagens.

---

## 3. Valores privados, utilidade e ZOPA

### Valores privados

Antes do diálogo, cada agente, **com a sua persona**, define numa chamada privada (`scoring/private_values.py`):

| Papel | Alvo | Reserva (walk-away) |
|---|---|---|
| Vendedor | `p̄_s`: maior preço que gostaria de receber | `p_s`: menor preço que aceita |
| Comprador | `p_b`: menor preço que gostaria de pagar | `p̄_b`: maior preço que aceita |

Os valores entram **apenas no prompt do próprio agente**, como "plano privado". O agente pode negociar livremente, mas não pode justificar uma oferta citando esses valores. Eles nunca são mostrados à contraparte e ficam salvos em `metadata.private_values` e em `*_private_values.json`.

**Limitação conhecida:** como cada lado define seus valores de forma independente, muitas vezes não há ZOPA (piso do vendedor acima do teto do comprador). Nesses casos o "sem acordo" é determinado pelos valores, não pela conversa.

### Utilidade (0–1 por papel)

$$u_s(p) = \frac{p - p_s}{\bar p_s - p_s} \qquad u_b(p) = \frac{\bar p_b - p}{\bar p_b - p_b}$$

0 = obteve a reserva; 1 = obteve o alvo; pode passar de 1 ou ficar abaixo de 0.

### ZOPA

$$z = \frac{P - L}{U - L}$$

`P` = preço final, `L` = reserva do vendedor, `U` = reserva do comprador. `z = 0` fica na reserva do vendedor e `z = 1` na do comprador.

### Utilidade conjunta (produto de Nash)

$$J = \frac{(P - p_s)(\bar p_b - P)}{(\bar p_b - p_s)^2} \in [0, 0.25]$$

Fica **indefinida** (com o motivo no relatório) quando não há ZOPA, quando a ZOPA é degenerada ou quando o preço cai fora dela.

---

## 4. Satisfação pós-negociação (PSI)

Baseado em Barry & Friedman (1998): 16 itens em escala 1–7, agrupados em 4 subescalas. São duas fontes:

- **Autorrelato:** cada agente responde em privado logo após o diálogo, com o próprio system prompt e o próprio histórico. São exigidos os 16 itens inteiros; respostas faltantes não são preenchidas com neutro.
- **Observador:** o juiz lê o transcript e responde do ponto de vista de cada agente.

O relatório mostra as duas fontes e a diferença entre elas (autorrelato − juiz).

### Subescalas

Os itens a3 e a5 são formulados de forma negativa e por isso são invertidos com `8 − x`, o que mantém a escala em 1–7:

$$a_{Outcome} = \tfrac14\,(a_1 + a_2 + (8 - a_3) + a_4)$$
$$a_{Self} = \tfrac14\,((8 - a_5) + a_6 + a_7 + a_8)$$
$$a_{Process} = \tfrac14\,(a_9 + a_{10} + a_{11} + a_{12})$$
$$a_{Relationship} = \tfrac14\,(a_{13} + a_{14} + a_{15} + a_{16})$$

### Itens

| Subescala | Itens |
|---|---|
| Resultado | 1. Quão satisfeito está com o seu próprio resultado (até que ponto os termos, ou a falta de acordo, o beneficiam)? · 2. Quão satisfeito está com o equilíbrio entre o seu resultado e o da contraparte? · 3. Sentiu que abriu mão ou "perdeu" nesta negociação? *(reverso)* · 4. Os termos são consistentes com princípios de legitimidade ou critérios objetivos? |
| Si mesmo | 5. "Perdeu prestígio" (danificou o seu senso de orgulho) na negociação? *(reverso)* · 6. Comportou-se de acordo com os seus princípios e valores? · 7. A negociação o fez sentir-se mais competente como negociador? · 8. Sente que se comportou apropriadamente? |
| Processo | 9. A contraparte considerou os seus desejos, opiniões ou necessidades? · 10. A contraparte ouviu as suas preocupações? · 11. O processo foi justo? · 12. Quão satisfeito está com a facilidade (ou dificuldade) de chegar a um acordo? |
| Relacionamento | 13. Que impressão geral a contraparte causou? · 14. A negociação o fez confiar na contraparte? · 15. Quão satisfeito está com o relacionamento com a contraparte? · 16. A negociação construiu uma boa base para um relacionamento futuro? |

Observação: alguns itens (4, 12) falam em "acordo" mesmo quando a run termina sem acordo. Isso vem do próprio instrumento e deve ser levado em conta na interpretação.

---

## 5. Desfecho

| Medida | Tipo |
|---|---|
| Agreement | `AGREEMENT` \| `NO_AGREEMENT`: exige confirmação explícita dos dois papéis |
| `ended_by` | `agreement` \| `no_agreement` (alguém declarou `[NO_AGREEMENT]`) \| `turn_limit` |
| Preço final | contínuo, sem binarização |
| Utilidade / ZOPA / J | contínuos (seção 3) |
| Turnos / duração | int / segundos |

A detecção de acordo é feita por palavras-chave (códigos explícitos), sem checagem semântica.

---

## 6. Desenho experimental

- **Condições de persona:** uma dimensão por vez, com a combinação de polos dos dois agentes no nome da run (`<dim> X - Y`, X = agent_1; I = positive, O = negative).
- **Condições de tática:** ancoragem ligada vs desligada. Nas runs anteriores à indução real da ancoragem, as duas condições usavam o mesmo prompt e precisam ser refeitas.
- **Contexto macro:** Condição A (com contexto macroeconômico) vs Condição B (`macro_context_enabled: false`, só a situação compartilhada).
- **Cenário neutro:** `neutral_negotiation` como linha de base com o mínimo de enquadramento.
- **Independência do juiz:** o juiz é um modelo diferente dos negociadores, para evitar viés de autoavaliação.

---

## Referências

- Barry, B., & Friedman, R. A. (1998). Bargainer characteristics in distributive and integrative negotiation. *Journal of Personality and Social Psychology, 74*(2), 345–359.
- Goldberg, L. R. (1992). The development of markers for the Big-Five factor structure. *Psychological Assessment, 4*(1), 26–42.
- John, O. P., & Srivastava, S. (1999). The Big Five trait taxonomy: History, measurement, and theoretical perspectives. In *Handbook of Personality* (BFI-44).
- Luce, R. D., & Raiffa, H. (1957). *Games and Decisions*. Wiley. (produto de Nash, utilidade conjunta)
