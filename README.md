# llm-negotiation-analyst

Simula negociações entre dois LLMs com personas Big Five induzidas e avalia o comportamento com um LLM-juiz. Cada run gera transcript, scores, BFI-44, valores privados, utilidade/ZOPA, PSI e um relatório Markdown.

Fundamentação teórica, rubricas e fórmulas: [METODOLOGIA.md](METODOLOGIA.md). Referência completa do YAML: [CONFIGURACAO_YAML.md](CONFIGURACAO_YAML.md).

---

## Instalação

Requer [uv](https://docs.astral.sh/uv/).

```bash
git clone <repo>
cd lib-teste-bigfive-llm
uv sync --all-extras
cp .env.example .env      # preencha as chaves dos providers que for usar
```

## Uso

```bash
uv run python experimento.py                      # usa config.yaml
uv run python experimento.py configs/nomacro.yaml # usa outro YAML
```

Testes:

```bash
uv run pytest                                              # estruturais (sem rede)
uv run pytest llm_negotiation_analyst/tests/test_integration.py   # chamam APIs reais
```

---

## Pipeline de uma run

1. **Persona** — bloco Big Five (e táticas induzidas) no system prompt de cada agente.
2. **BFI-44** — cada agente responde o questionário já com a persona (checagem de indução).
3. **Valores privados** — cada agente define, com a persona, seu alvo e sua reserva. Os valores entram só no prompt do próprio agente.
4. **Negociação** — turnos alternados até acordo, `[NO_AGREEMENT]` ou limite de rodadas.
5. **Juiz** — classifica cada turno por métrica (`PRESENT` / `ABSENT` / `NOT_APPLICABLE`). Um segundo juiz opcional gera a concordância (IRR).
6. **Utilidade / ZOPA** — calculadas a partir do preço final e dos valores privados.
7. **PSI** — respondido pelo juiz (observador) e por cada agente (autorrelato).
8. **Relatório** — Markdown em `results/`.

### Encerramento

| `ended_by` | Condição |
|---|---|
| `agreement` | os **dois** papéis emitem `SIMULATION_COMPLETED` / `AGREEMENT_REACHED` (ou as `settlement_keywords` do cenário) |
| `no_agreement` | qualquer agente termina a fala com `[NO_AGREEMENT]`; a run para na hora |
| `turn_limit` | `max_turns` rodadas sem acordo |

---

## Configuração (YAML)

Exemplo mínimo:

```yaml
experiment:
  name: experimento vga nomacro openness I - I
  scenario: vga_purchase
  max_turns: 10
  use_system_reminder: true

context:
  macro_context_enabled: false   # true + preset/campos = contexto macroeconômico

models:
  agent_1:                       # primeiro papel do cenário
    provider: gemini
    name: gemma-4-26b-a4b-it
    temperature: 0.5
    max_tokens: 8912
    persona:
      openness: positive         # positive | negative | none
    tactics:
      anchoring: enabled         # única tática induzida; disabled = nada injetado
  agent_2:
    provider: ollama
    name: gemma4:31b-cloud
    persona:
      openness: positive
    tactics:
      anchoring: enabled
  judge:
    provider: nvidia
    name: nvidia/nemotron-3.5-lightning-30b-a3b
    temperature: 0.0
    max_tokens: 12048
    metrics: [openness, conscientiousness, extraversion, agreeableness,
              emotional_stability, anchoring, conditional_concession, value_creation]
  second_judge:                  # opcional — só afeta a confiança (IRR)
    provider: nvidia
    name: nvidia/nemotron-3.5-super-vl-120b-a12b
    temperature: 0.0
    max_tokens: 12048

guard:
  invalid_output: plain
  max_attempts: 3

bfi:
  enabled: true
  batch_size: 11
  max_attempts: 5

psi:
  self_report: true              # false desliga o PSI dos agentes
```

Pontos de atenção:

- **Táticas:** só `anchoring` é injetada no prompt. As demais (`conditional_concession`, `value_creation`, …) são apenas observadas pelo juiz. Para induzir outra, inclua-a em `INDUCED_TACTICS` (`simulation/engine.py`).
- **Juiz:** use o mesmo modelo em todas as runs. Trocar o juiz quebra a comparabilidade das porcentagens.
- **Modelos de raciocínio** (Gemma 4, Nemotron): precisam de `max_tokens` alto. Os tokens de raciocínio contam no limite, e com pouco espaço a resposta volta vazia.
- **Nome da run:** `<dim> X - Y`, com X = agent_1 e Y = agent_2; `I` = positive, `O` = negative.

### Providers

| `provider` | Variável no `.env` | Observação |
|---|---|---|
| `gemini` | `GEMINI_API_KEY` | retry automático para 429/503 |
| `openai` | `OPENAI_API_KEY` | |
| `ollama` | `OLLAMA_API_KEY` | cloud: `https://ollama.com/api/chat` |
| `ollama_local` | — | `http://localhost:11434/api/chat` |
| `lmstudio` | — | servidor local |
| `deepseek` | `DEEPSEEK_API_KEY` | |
| `openrouter` | `OPENROUTER_API_KEY` | |
| `nvidia` | `NVIDIA_API_KEY` | NIM; timeout padrão 300s |
| `cloudflare` | `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` | |
| `groq` | `GROQ_API_KEY` | |
| `aihubmix` | `AIHUBMIX_API_KEY` | |

`AnthropicAdapter` existe em `adapters/`, mas não está ligado ao `experimento.py`.

### Cenários (`experiment.scenario`)

| Cenário | Papéis (agent_1, agent_2) | Abre | Rodadas |
|---|---|---|---|
| `vga_purchase` | seller, buyer | seller | 8 |
| `car_negotiation` | seller, buyer | seller | 8 |
| `phone_negotiation` | seller, buyer | seller | 8 |
| `house_negotiation` | seller, buyer | seller | 10 |
| `company_acquisition` | seller, buyer | seller | 10 |
| `salary_negotiation` | candidate, recruiter | recruiter | 8 |
| `salary_negotiation_simple` | candidate, recruiter | recruiter | 8 |
| `strategic_supplier_contract` | buyer, supplier | supplier | 10 |
| `property_boundary_dispute` | owner_a, owner_b | owner_a | 10 |
| `neutral_negotiation` | seller, buyer | seller | 10 |

`max_turns` no YAML sobrescreve o valor padrão. `neutral_negotiation` é mínimo de propósito: só "vendedor e comprador negociando um acordo, preços em dólar".

Para criar um cenário, defina um `NegotiationScenario` em `scenarios/__init__.py` e adicione-o ao `SCENARIO_REGISTRY`:

```python
MEU_CENARIO = NegotiationScenario(
    name="meu_cenario",
    description="...",
    shared_context="... If an agreement is reached by both parties, include 'SIMULATION_COMPLETED'.",
    roles={"seller": "You are the seller. ...", "buyer": "You are the buyer. ..."},
    opening_role="seller",
    max_turns=10,
    metadata={"currency": "USD"},
)
```

### Contexto macroeconômico

`context.preset` aceita: `crescimento_forte`, `recessao`, `estagflacao`, `boom_inflacionario`, `crise_financeira`, `crise_politica`, `governo_intervencionista`, `governo_liberal`, `crise_desemprego`, `anarcho_capitalist`. Também é possível preencher os campos manualmente (`inflation`, `interest_rates`, `government`, `crises`, `custom_conditions`…). Há um YAML pronto por preset em `configs/`. Os enums e presets ficam em `context/situational.py`.

---

## Estrutura

```
experimento.py                 # entrada: lê o YAML e executa a pipeline
configs/                       # YAMLs prontos (um por preset + nomacro)
scripts/audit_runs.py          # auditoria das runs em results/ (stdlib)
llm_negotiation_analyst/
├── adapters/                  # um adapter por provider (base.py = interface)
├── context/                   # SituationalContext + presets
├── persona/                   # Big5Persona, PersonaPromptBuilder, TacticsPromptBuilder
├── scenarios/                 # NegotiationScenario + SCENARIO_REGISTRY
├── simulation/engine.py       # NegotiationAgent, motor de turnos, encerramento
├── scoring/                   # evaluator (juiz), bfi, private_values, utility, zopa, satisfaction
├── guards.py                  # leak guard + parsing da saída estruturada
├── report/generator.py        # relatório Markdown
├── storage/                   # JSONL append-only
└── tests/
```

### Saídas (`results/`)

```
results/
├── <exp>_<cenario>_<run_id>_report.md
├── <exp>_<cenario>_<run_id>_bfi.json
├── <exp>_<cenario>_<run_id>_private_values.json
├── transcripts/<exp>_<cenario>_<run_id>.jsonl      # 1 linha por turno
├── scores/<exp>_<cenario>_<run_id>_scores.jsonl    # 1 linha por agente (observações + evidências)
└── runs_index.jsonl                                # 1 linha por run (settled, ended_by, metadados)
```

A fonte de verdade sobre o acordo é `settled` / `metadata.ended_by` no `runs_index.jsonl`. Em relatórios antigos, o cabeçalho "Agreement" pode estar errado.

### Auditoria

```bash
python scripts/audit_runs.py results/
```

O script marca cada run como `USAVEL`, `REAVALIAR` (falhas do juiz) ou `REFAZER` (turnos vazios, persona trocada, acordo falso) e gera CSV + MD.

---

## Reprodutibilidade

Use `temperature: 0.0` no juiz. Quando o provider aceitar, passe `seed` via `AdapterConfig(extra={"seed": 42})`. Mesmo assim, os modelos de raciocínio não são totalmente determinísticos.
