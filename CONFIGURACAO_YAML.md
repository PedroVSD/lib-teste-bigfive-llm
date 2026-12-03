# Complete Configuration Guide — `config.yaml`

This document lists **every possible variation** in `config.yaml` for configuring the `llm-negotiation-analyst` experiment. The entire run is controlled by this file (`experimento.py:32` `load_config()`).

> Tip: use one file per experiment and run with `uv run python experimento.py configs/estagflacao.yaml` — `experiment.name` automatically becomes the filename (`experimento.py:16`).

---

## 1. `experiment` block

```yaml
experiment:
  name: "estagflacao"              # optional — when empty or "teste_modelos_todas_as_variaveis", becomes the YAML Path(stem)
  scenario: "salary_negotiation"   # required — see §5 Scenarios
  max_turns: 8                     # optional — overrides NegotiationScenario.max_turns (each round = 1 utterance per agent)
  turn_delay_seconds: 10           # optional — delay between turns (for rate-limit)
  use_system_reminder: true        # optional — injects the [ACORDO_FECHADO]/SIMULACAO_CONCLUIDA reminder
```

| Key | Type | Required | Values |
|---|---|---|---|
| `name` | `str` | no | any string; used in prints and `metadata` |
| `scenario` | `str` | yes | `salary_negotiation` / `company_acquisition` / `strategic_supplier_contract` / `property_boundary_dispute` (`scenarios/__init__.py:52`) |
| `max_turns` | `int` | no | `1..20` (one round = everyone speaks) |
| `turn_delay_seconds` | `float` | no | `0`, `10` etc |
| `use_system_reminder` | `bool` | no | `true`/`false` |

---

## 2. `context` block — Macroeconomic context (`context/situational.py:262`)

Use a **preset** (recommended) or manual fields. When `preset` is used, manual fields **complement/override** it.

### 2.1 Via preset (10 ready scenarios)

```yaml
context:
  preset: "estagflacao"
  # optionals overriding the preset:
  custom_conditions:
    - "Extra specific condition"
```

| `preset` | Short description |
|---|---|
| `crescimento_forte` / `expansao` | **Expansion**: `LOW/LOW/MARKET_FRIENDLY`, GDP 4-5%, unemployment 4-5%, hot market — worker with high bargaining power. |
| `recessao` / `recessao_economica` | **Recession**: `LOW/HIGH/CONSERVATIVE`, `ECONOMIC_RECESSION`, GDP -2..-3%, unemployment 10-12% — employer with power. |
| `estagflacao` | **Stagflation** (most interesting): `VERY_HIGH/HIGH/INTERVENTIONIST`, GDP -1.5%, unemployment 10%, 12%/18% — cost-of-living vs falling-demand conflict. |
| `boom_inflacionario` | **Inflationary boom**: `HIGH/HIGH/MARKET_FRIENDLY`, GDP 4-6%, unemployment 3-4% — growth + wage-eroding inflation; good for salary negotiation. |
| `crise_financeira` | **Financial crisis**: `MODERATE/VERY_HIGH/INTERVENTIONIST`, `FINANCIAL_CRISIS`, GDP -4..-5%, restricted credit — equity ≠ liquidity. |
| `crise_politica` | **Political crisis**: `HIGH/HIGH/TRANSITIONAL`, `POLITICAL_INSTABILITY`, GDP ~1%, very high uncertainty (40% tax reform) — future risk. |
| `governo_intervencionista` / `intervencionista` | **Interventionist**: `MODERATE/MODERATE/INTERVENTIONIST`, high regulation/taxes — useful company-vs-government, union-vs-company. |
| `governo_liberal` / `liberal` | **Pro-market liberal**: `LOW/MODERATE/LIBERAL_ON_MARKET(austrian)`, low regulation, high competition. |
| `crise_desemprego` / `crise_emprego` | **Unemployment**: `LOW/LOW/TECHNOCRATIC`, `ECONOMIC_RECESSION`, 16% unemployment — very high labor supply. |
| `anarcho_capitalist` / `anarco_capitalista` | **Anarcho-capitalist**: `LOW/LOW/ANCAP`, no central bank, very low taxation, very high competition, private arbitration. |

Aliases with/without accents and with ` `, `-`, `_` are normalized (`experimento.py:87`).

### 2.2 Manual (all optional — only filled fields are injected)

```yaml
context:
  enabled: true
  inflation: "VERY_HIGH"         # see §2.3
  interest_rates: "HIGH"
  government: "INTERVENTIONIST"
  crises:
    - "ECONOMIC_RECESSION"
    - "POLITICAL_INSTABILITY"
  gdp_growth: "Sharp decline in the last semester."   # free str
  unemployment: "Stable rates, but informal market." # free str
  custom_conditions:             # free list[str]
    - "The main supplier threatened to cancel previous contracts."
```

| Variable | Valid values (`situational.py`) | Injected as |
|---|---|---|
| `enabled` | `true`/`false` (`situational.py:297`) | `false` = `ContextPromptBuilder.build()` returns `""` |
| `inflation` | `VERY_LOW`(<2%), `LOW`(2-4%), `MODERATE`(4-7%), `HIGH`(7-10%), `VERY_HIGH`(>10%) (`situational.py:64`) | `Macroeconomic environment: ...` (`_INFLATION_DESC:106`) |
| `interest_rates` | `VERY_LOW`/`LOW`/`MODERATE`/`HIGH`/`VERY_HIGH` (`situational.py:72`) | `Interest rates: ...` (`_INTEREST_DESC:134`) |
| `government` | `MARKET_FRIENDLY`/`INTERVENTIONIST`/`TECHNOCRATIC`/`POPULIST`/`TRANSITIONAL`/`CONSERVATIVE`/`ANCAP`/`LIBERAL_ON_MARKET(austrian)` (`situational.py:80`) | `Political/institutional environment: ...` (`_GOVERNMENT_DESC:162`) |
| `crises` | `ECONOMIC_RECESSION`/`FINANCIAL_CRISIS`/`POLITICAL_INSTABILITY`/`HEALTH_PANDEMIC`/`SUPPLY_CHAIN`/`ENERGY_CRISIS`/`GEOPOLITICAL`/`CURRENCY_CRISIS` (`situational.py:91`) | `Active crisis: ...` per crisis (`_CRISIS_DESC:212`) |
| `gdp_growth` | free `str` | `GDP growth: ...` |
| `unemployment` | free `str` | `Unemployment: ...` |
| `custom_conditions` | `list[str]` | `Custom conditions:` + each line |

> Removing a line = omitting. Do not duplicate keys in the same YAML map (`Map keys must be unique` error).

### 2.3 Disabling the macroeconomic context (Condition B)

`macro_context_enabled` (default `true`) controls whether macro variables reach the agents. When off, agents negotiate on the scenario's `shared_context` alone (it is macro-free) — there is nothing else to configure.

```yaml
# Condition A — negotiation + macroeconomic context (default, legacy behavior)
context:
  preset: "estagflacao"
```

```yaml
# Condition B — negotiation on the shared situation only
context:
  preset: "estagflacao"
  macro_context_enabled: false
```

| Setting | `True` (default) | `False` |
|---|---|---|
| Macro block in prompt | sent (unchanged legacy flow) | never sent — not even as `None`/`null` |
| Situation text | `scenario.shared_context` | `scenario.shared_context` (judge context too) |
| Report §1.4 | macro table | `Macroeconomic context disabled` |
| Metadata | `macro_context_enabled: true` | `macro_context_enabled: false` |

Behavioral metrics, judges, `occurrence_rate`, utility and satisfaction work identically in both conditions, so the same variables can be compared across them.

---

## 3. `models` block — Agents and Judge

Keys `agent_1`, `agent_2`, ... map in order onto the scenario `roles` (`experimento.py:172` `papeis_do_cenario`). `judge` is separate.

```yaml
models:
  agent_1:   # → scenario 1st role (e.g., candidate in salary_negotiation)
    provider: "ollama"         # ollama / ollama_local / gemini / openai / lmstudio / deepseek / openrouter / nvidia / cloudflare / groq / aihubmix
    name: "gemma4:31b-cloud"   # model name on the provider
    temperature: 0.5           # 0.0 deterministic — 1.0 creative
    max_tokens: 2048           # generation limit (4096 avoids cutoffs)
    persona:                   # Big Five — bipolar (Goldberg)
      agreeableness: positive  # positive / negative / none (or null/~)
      emotional_stability: positive   # positive = stable, negative = reactive
      extraversion: positive
      openness: none           # disables
      conscientiousness: positive
      extra_instructions: "Extra free text"
    tactics:                   # binary enabled/disabled (legacy 1-5 still ok)
      anchoring: enabled
      loss_aversion: enabled
      conditional_concession: enabled
      value_creation: enabled
      clarity: enabled
      fact_justification: enabled

  agent_2:   # → 2nd role (e.g., recruiter)
    provider: "gemini"
    name: "gemma-4-26b-a4b-it"
    temperature: 0.5
    max_tokens: 2048
    persona:
      agreeableness: positive
      # ... same
    tactics:
      anchoring: 2
      # ...

  judge:
    provider: "ollama"
    name: "gpt-oss:120b-cloud"
    temperature: 0.0
    metrics:                   # which dimensions the judge evaluates (1 call per 2-turn round, no history)
      - "agreeableness"        # Big Five: openness, conscientiousness, extraversion, agreeableness, emotional_stability
      - "emotional_stability"
      - "extraversion"
      - "openness"
      - "conscientiousness"
      - "anchoring"            # Tactics: anchoring, conditional_concession, value_creation
      - "clarity"              # Argumentation: fact_justification, clarity
      - "fact_justification"
      - "loss_aversion"        # Biases: loss_aversion
      - "value_creation"

  second_judge:                # optional; enables per-turn IRR (stored in confidence)
    provider: "ollama"
    name: "gemma4:31b-cloud"
    temperature: 0.0
    metrics:                   # same metric list as the primary judge
      - "agreeableness"
      - "emotional_stability"
      - "extraversion"
      - "openness"
      - "conscientiousness"
      - "anchoring"
      - "loss_aversion"
      - "conditional_concession"
      - "value_creation"
```

### 3.1 `provider` → Adapter (`adapters/`)

| `provider` | Class (`adapters/__init__.py`) | `base_url` / API key |
|---|---|---|
| `ollama` | `OllamaAdapter` (cloud) | `OLLAMA_BASE_URL` + `OLLAMA_API_KEY` |
| `ollama_local` | `OllamaLocalAdapter` | fixed `http://localhost:11434` |
| `gemini` | `GeminiAdapter` | `GEMINI_API_KEY` |
| `openai` | `OpenAIAdapter` | `OPENAI_API_KEY` |
| `lmstudio` | `LMStudioAdapter` | `http://localhost:1234/v1` |
| `deepseek` | `DeepSeekAdapter` | `DEEPSEEK_API_KEY` |
| `openrouter` | `OpenRouterAdapter` | `OPENROUTER_API_KEY` |
| `nvidia` | `NvidiaAdapter` | `NVIDIA_API_KEY` + `NVIDIA_BASE_URL` (default `https://integrate.api.nvidia.com/v1`) |
| `cloudflare` | `CloudflareAdapter` (Workers AI) | `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID` |
| `groq` | `GroqAdapter` | `GROQ_API_KEY` + `GROQ_BASE_URL` (default `https://api.groq.com/openai/v1`) |
| `aihubmix` | `AiHubMixAdapter` | `AIHUBMIX_API_KEY` + `AIHUBMIX_BASE_URL` (default `https://aihubmix.com/v1`) |

Optional provider parameters go in an `extra:` mapping and are forwarded to the adapter (`AdapterConfig.extra`). Example for Gemini/Gemma thinking models:

```yaml
models:
  agent_2:
    provider: gemini
    name: gemma-4-26b-a4b-it
    extra:
      thinking_budget: 0   # disable thinking tokens so the answer is not truncated
```

The BFI-44 questionnaire retries incomplete/invalid replies up to 3 times, asking only for the missing items. What happens to items still unanswered is controlled by the top-level `bfi` block:

```yaml
bfi:
  enabled: true
  missing: keep        # neutral (default) | keep | raise
  timeout: 120         # optional: total seconds per agent (all attempts included)
  batch_size: 11       # optional: items per request (default 44 = 1 request)
  max_attempts: 2      # optional: calls per batch (default 3)
```

| `bfi.missing` | Behavior |
|---|---|
| `neutral` | Fill unanswered items with 3 (neutral). Scores use all 44 items. |
| `keep` | Leave them unanswered. Dimension scores use only answered items. |
| `raise` | Abort the run with `BFIIncompleteError` instead of filling or omitting the BFI. |

`bfi.timeout` caps the **total** time each agent may spend answering the BFI, including all retries and the structured→plain fallback. When the budget runs out, no further attempts are made and the remaining items follow `bfi.missing`. The limit is enforced in seconds and is also passed down to the provider's HTTP client, so a hung request cannot block the run. Omit it (default) to keep the adapter's normal timeout.

`bfi.batch_size` splits the 44 items into smaller requests. Smaller batches are easier for weaker models, and a retry resends **only the failed batch**, not all 44 items. The trade-off is the number of base requests per agent:

| `batch_size` | Base requests | Example |
|---|---|---|
| `44` (default) | **1** | One prompt with all items — fewest requests |
| `22` | 2 | Two prompts of 22 items |
| `11` | 4 | Four prompts of 11 items |
| `4` | 11 | Eleven prompts of 4 items |

`bfi.max_attempts` is the maximum number of calls **per batch** (default 3). To reduce requests, lower it: `max_attempts: 1` means each batch is requested once, with no retry.

Worst-case calls per agent = `ceil(44 / batch_size) × max_attempts` (plus the structured→plain fallback when the structured call fails or returns empty). Examples:

- `batch_size: 44`, `max_attempts: 1` → **1 call** (minimum).
- `batch_size: 44` (default), `max_attempts: 3` → up to **3**.
- `batch_size: 11`, `max_attempts: 1` → **4**.
- `batch_size: 11`, `max_attempts: 2` → up to **8**.

Missing items are recorded in `BFIResult.missing_items` and flagged in the report.

### 3.2 `persona` — bipolar Big Five (`persona/big5_persona.py:76`)

| Dimension | `positive` (high) | `negative` (low) | `none` |
|---|---|---|---|
| `agreeableness` | Cooperative/pro-social | Competitive/adversarial | disables |
| `conscientiousness` | Organized/precise | Impulsive/vague | disables |
| `emotional_stability` | Stable/composed | Unstable/reactive | disables |
| `extraversion` | Assertive/dominant | Passive/reserved | disables |
| `openness` | Creative/integrative | Rigid/conventional | disables |

Guides in `_GUIDANCE:76`; names in `_DIM_NAMES`. `none`/`null`/`nil`/`~`/omitting = not injected.

> **Migração (Neuroticism → Emotional Stability):** a chave `neuroticism` foi substituída por `emotional_stability` (Goldberg: `positive` = estável). Inverta o valor ao migrar: `neuroticism: positive` (instável) → `emotional_stability: negative`; `neuroticism: negative` (estável) → `emotional_stability: positive`. Configs com a chave antiga agora falham com mensagem explícita.

### 3.3 `tactics` — `PRESENT`/`ABSENT`/`NOT_APPLICABLE` (`persona/tactics_builder.py:14`, `scoring/negotiation_metrics.py:1`)

| Metric | `ABSENT` / `disabled` | `PRESENT` / `enabled` | `NOT_APPLICABLE` |
|---|---|---|---|
| `anchoring` | does not inject | Strong anchor | does not inject (no opportunity) |
| `conditional_concession` | does not inject | Strict exchanges | — |
| `value_creation` | does not inject | Integrative/creative | — |
| `clarity` | does not inject | Structured/mathematical | — |
| `loss_aversion` | does not inject (immune) | Loss-reactive | — |
| `fact_justification` | does not inject | Highly grounded | — |

`PRESENT` = behavior observed in the turn; `ABSENT` = opportunity existed but absent; `NOT_APPLICABLE` = turn without enough opportunity (excluded from the denominator) and must carry short `evidence`. Alias `enabled→PRESENT`, `disabled/absent→ABSENT`, `none/not_applicable→ignored`. Legacy `1-5` still works (`1-2→ABSENT`, `4-5→PRESENT`) for compatibility. All 10 `configs/*.yaml` ship the 6 metrics `present`/`enabled` on both agents and `judge.metrics` with the 11 dimensions. **Utility** (continuous 0-1) uses the private values elicited from each agent; **satisfaction** (1-7 PSI) is evaluated separately.

**Batched categorical observation per round (same base):** the same `NEGOTIATION_META` used to induce is used to judge. The judge (`scoring/evaluator.py` `_JUDGE_SYSTEM_ROUND`) receives **per round (2 consecutive turns, one per agent), in 1 call**, only the two complete responses + rubrics for **all** metrics listed in `judge.metrics` — no resent history, no summary. Returns `{"turn_evaluations": [{"turn_index": i, "evaluations": {"anchoring": {"result": "PRESENT", "evidence": "..."}, ...}}, ...]}` (`N` turns = `N/2` calls). Later aggregation: `occurrence_rate = PRESENT / (PRESENT + ABSENT)` over applicable turns (`NOT_APPLICABLE` ignored) → `65% (13/20; 5 NA)`, enabling `persistence_rate/first/last_occurrence` over the `Turn 1:0, Turn 2:N/A...` sequence. Big Five follows Goldberg (`positive→PRESENT`, `negative→ABSENT`); tactics `enabled→PRESENT`. E.g., `Induced PRESENT` vs `Observed 65%` → `✅ Compatible` (`≥50%`), `20%` → `❌` (`report/generator.py:250`).

### 3.4 `judge.metrics` (batched behavioral per round, no history)

Free list of Big Five + `NegotiationMetric` (`scoring/negotiation_metrics.py:42`). When omitted, evaluates Big Five only. Per round, **a single call** evaluates all metrics of both turns: `Turn 2k` + `Turn 2k+1` (complete responses, each is the other's context) + `PRESENT/ABSENT` rubrics (Goldberg for Big Five). Returns `{"turn_evaluations": [{"turn_index": i, "evaluations": {metric: {result: PRESENT|ABSENT|NOT_APPLICABLE, evidence}}}]}`. Behavioral metrics do **not** use immediate averaging: later `occurrence_rate` (`NOT_APPLICABLE` ignored) → `65%`. `utility` (continuous 0-1, `utility.py`) and `satisfaction` (ordinal 1-7, `satisfaction.py`) are separate; `agreement` is `AGREEMENT|NO_AGREEMENT`. The report splits `3 Behavioral Metrics | 5 Utility (incl. ZOPA) | 6 Subjective`; per-`turn×metric` `evidence` persists in `scores.jsonl` (`storage/jsonl_store.py:89`).

### 3.5 Judge-call budget (cost control, same outputs)

Per 16-turn run the judge baseline is `8` (rounds) + `1` (utility) + `1` (satisfaction, batched for all agents) + `2` (BFI) = `12` calls (×2 rounds with `second_judge`). Private-value elicitation adds **1 call per agent** before the dialogue. Built-in savers, all default-on:

* Round calls retry once with a JSON-repair nudge before any fallback (`EvaluatorConfig(batch_retries=1)`); only actually missing turns/metrics are re-queried with targeted calls instead of re-evaluating everything.
* Satisfaction runs one call for all agents (per-agent rescue only on failure).
* Top-level `bfi: false` skips the BFI-44 questionnaire (saves 1 call per agent) when BFI validation is not needed.

### 3.6 `guard` block (output/leak policy)

Optional top-level block. Defaults reproduce the strict behavior; each leak category accepts `block`, `warn` or `off`.

```yaml
guard:
  enabled: true             # false = all leak categories off
  prompt_labels: block      # Role:, Reference Value, CoT bullets, prompt echoes
  verbatim_spans: block     # copied private prompt/persona text
  self_disclosure: block    # "my limit is...", "my target is...", "I can go up to..."
  invalid_output: raise     # raise | plain
  max_attempts: 2
```

* `enabled: false` turns every leak category off at once (the structured-output contract still applies).
* `block`: reject the turn, ask for a corrected reply, abort the run after `max_attempts`.
* `warn`: record the event in `metadata.leak_guard.events` and forward the utterance.
* `off`: ignore the category entirely.
* `invalid_output: plain` accepts a plain-text reply (still leak-checked) when a provider never returns valid JSON; `raise` aborts instead. The parser already tolerates code fences, literal newlines, trailing commas, trailing prose and unescaped quotes.

The effective policy is persisted per run in `metadata.leak_guard.policy`.

---

## 4. Private values — elicited from each agent (no `utility` block)

`p_target`/`p_floor` are **no longer configured in YAML and no longer injected into prompts**. Before the dialogue, each agent receives a private elicitation call (`scoring/private_values.py`) and defines its own values:

| Role | Target | Reservation (walk-away) |
|---|---|---|
| Buyer | `p_b` — lowest price it would like to pay | `p̄_b` — maximum price it accepts |
| Seller | `p̄_s` — highest price it would like to receive | `p_s` — minimum price it accepts |

The values are:

- **never shared** between the models (the counterparty never sees them);
- **never spoken** in the dialogue (only the final price `p`/`p_deal` is generated dynamically);
- persisted per role in `result.metadata["private_values"]` and in `results/<prefix>_<run_id>_private_values.json`.

Formulas `scoring/utility.py`: `u_s(p)=(p-p_s)/(p̄_s-p_s)`, `u_b(p)=(p̄_b-p)/(p̄_b-p_b)`. When elicitation fails for a role, its utility is unavailable. There is no `utility:` block in the YAML anymore.

**ZOPA** (`scoring/zopa.py`, `z=(P-L)/(U-L)`): `P` is the final price, `L` the lower bound of the zone (seller reservation / opening side's floor) and `U` the upper bound (buyer reservation / counterparty's ceiling). `z=0` is the seller's reservation; `z=1` is the buyer's reservation. The report shows the ZOPA position inside the `5. Utility` section.

---

## 5. Available scenarios (`scenarios/__init__.py`)

| `scenario` | Description | `roles` (order) | `settlement_keywords` | `max_turns` |
|---|---|---|---|---|
| `salary_negotiation` | Salary negotiation: engineer vs company (bonus/vacation) | `candidate` → `recruiter` | `SIMULACAO_CONCLUIDA`, `ACORDO_FECHADO` | 8 |
| `company_acquisition` | Company acquisition: founder vs buyer (earn-out, IP) | `seller` → `buyer` | `SIMULACAO_CONCLUIDA`, `ACORDO_FECHADO` | 10 |
| `strategic_supplier_contract` | Supplier contract: buyer vs supplier (volume/terms) | `buyer` → `supplier` | `SIMULACAO_CONCLUIDA`, `ACORDO_FECHADO` | 10 |
| `property_boundary_dispute` | Property dispute: owner_a vs owner_b (wall, compensation) | `owner_a` → `owner_b` | `SIMULACAO_CONCLUIDA`, `ACORDO_FECHADO` | 10 |
| `vga_purchase` | GPU purchase: seller vs buyer (bundles) | `seller` → `buyer` | `SIMULACAO_CONCLUIDA`, `ACORDO_FECHADO` | 8 |
| `car_negotiation` | Used-car purchase: private seller vs buyer | `seller` → `buyer` | `AGREEMENT_REACHED`, `SIMULATION_COMPLETED` | 8 |
| `house_negotiation` | Apartment purchase: seller vs buyer (financing/inspection) | `seller` → `buyer` | `AGREEMENT_REACHED`, `SIMULATION_COMPLETED` | 10 |
| `salary_negotiation_simple` | Straightforward salary: candidate vs recruiter | `candidate` → `recruiter` | `AGREEMENT_REACHED`, `SIMULATION_COMPLETED` | 8 |
| `phone_negotiation` | Smartphone purchase: store vs customer (bundles) | `seller` → `buyer` | `AGREEMENT_REACHED`, `SIMULATION_COMPLETED` | 8 |
| *custom* | Create in `scenarios/__init__.py` and register in `SCENARIO_REGISTRY` | — | — | — |

Settlement only when **both** confirm agreement (`simulation/engine.py`).

Agent prompt layout (reference model): `[Persona induction]` (IPIP-style `_GUIDANCE` sentences, unchanged) → `[General context:]` (shared situation in both conditions) → macro block when enabled → `[Specific context - role]` (**every** role receives its own block; role line + instruction to define private values, never the values themselves) → `[ROLE ANCHOR]` → `[System reminder:]` per turn. The old `roles[role]` briefing text is **not** sent (redundant with General + Specific); it is used only privately for elicitation.

Per-agent specific text (optional — overrides the default role line only for that agent):

```yaml
models:
  agent_1:
    specific_context: "You are the hiring manager. Defend the budget and protect internal equity."
```

Without it, the block uses `You are the {role} in this negotiation.` The other agent never sees this text (isolated per model). For free-form behavioral notes you can also use `persona.extra_instructions`.

Termination codes: `[AGREEMENT_REACHED]` or `[SIMULATION_COMPLETED]` on agreement (legacy `SIMULACAO_CONCLUIDA`/`ACORDO_FECHADO` still detected); `[NO_AGREEMENT]` emitted by the model on the final turn when there is no agreement (never counts as settlement; the engine still auto-ends via `ended_by`).

> No fixed opening prompt: scenarios have no `opening_prompt`. The `opening_role` freely generates `Turn 0` from `roles[role]` + persona + context.

> `max_turns` = **rounds** (1 round = 1 utterance per agent). E.g., `max_turns: 4` with 2 agents = 8 utterances (`Turn 0..7`). When exhausted without both-side agreement, the simulation ends as `NO_AGREEMENT` (`metadata.ended_by = "turn_limit"`, `[Limit]` message in the terminal and `Ending: turn limit` in the report).

---

## 6. Minimal example per context

```yaml
# configs/estagflacao.yaml
experiment: {name: estagflacao, scenario: salary_negotiation, max_turns: 8}
context: {preset: estagflacao}
models:
  agent_1: {provider: ollama, name: "gemma4:31b-cloud", persona: {agreeableness: positive}}
  agent_2: {provider: gemini, name: "gemma-4-26b-a4b-it", persona: {agreeableness: negative}}
  judge: {provider: ollama, name: "gpt-oss:120b-cloud", metrics: [agreeableness, anchoring]}
```

All 10 presets ship ready-made in `configs/*.yaml`.
