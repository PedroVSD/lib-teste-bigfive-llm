"""
Unit tests — categorical behavioral metrics.

Run with: pytest tests/ -v
"""

import json
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from llm_negotiation_analyst.adapters.base import LLMAdapter, AdapterConfig
from llm_negotiation_analyst.scenarios import SALARY_NEGOTIATION, SCENARIO_REGISTRY, NegotiationScenario
from llm_negotiation_analyst.context import SituationalContext, InflationLevel
from llm_negotiation_analyst.simulation.engine import SimulationEngine, NegotiationResult
from llm_negotiation_analyst.scoring.big5 import Dimension, BIG5_META, BehavioralResult, BehaviorObservation
from llm_negotiation_analyst.scoring.negotiation_metrics import NegotiationMetric
from llm_negotiation_analyst.scoring.evaluator import Evaluator, EvaluatorConfig, AgreementResult
from llm_negotiation_analyst.scoring.utility import UtilityCalculator, RoleUtilityParams, UtilityResult
from llm_negotiation_analyst.scoring.private_values import elicit_private_values_for_role
from llm_negotiation_analyst.scoring.zopa import compute_zopa
from llm_negotiation_analyst.scoring.satisfaction import SatisfactionEvaluator
from llm_negotiation_analyst.storage.jsonl_store import StorageManager
from llm_negotiation_analyst.report.generator import generate_report


class MockAdapter(LLMAdapter):
    def __init__(self, response: str = "I agree to your proposal. We have a deal.", model: str = "mock-v1"):
        super().__init__(model=model, config=AdapterConfig())
        self._response = response
    def complete(self, messages: list[dict], **kwargs) -> str:
        return self._response


class MockJudge(LLMAdapter):
    """Batch judge: returns evaluations for all metrics in one call."""
    def __init__(self, result: str = "PRESENT", model: str = "mock-judge"):
        super().__init__(model=model)
        self._result = result
        self.call_count = 0
        self.last_prompt = ""
    def complete(self, messages: list[dict], **kwargs) -> str:
        self.call_count += 1
        self.last_prompt = messages[-1]["content"] if messages else ""
        # Build evaluations for all possible metrics so any subset is covered
        all_ids = ["openness","conscientiousness","extraversion","agreeableness","emotional_stability",
                   "anchoring","conditional_concession","value_creation",
                   "fact_justification","clarity","loss_aversion"]
        evals = {mid: {"result": self._result, "evidence": f"Mock evidence for {self._result} on {mid}"} for mid in all_ids}
        return json.dumps({"evaluations": evals})


class SequenceJudge(LLMAdapter):
    """Batch judge that cycles result per call (per turn) for agreeableness."""
    def __init__(self, results: list[str], model: str = "seq-judge"):
        super().__init__(model=model)
        self.results = results
        self.idx = 0
        self.call_count = 0
    def complete(self, messages: list[dict], **kwargs) -> str:
        r = self.results[self.idx % len(self.results)]
        self.idx += 1
        self.call_count += 1
        # Return batch with agreeableness varying, others as PRESENT (to not affect that metric's counts)
        all_ids = ["openness","conscientiousness","extraversion","agreeableness","emotional_stability",
                   "anchoring","conditional_concession","value_creation",
                   "fact_justification","clarity","loss_aversion"]
        evals = {}
        for mid in all_ids:
            if mid == "agreeableness":
                evals[mid] = {"result": r, "evidence": f"evidence {r}"}
            else:
                evals[mid] = {"result": "PRESENT", "evidence": "other"}
        # For tests that use only agreeableness, this suffices
        return json.dumps({"evaluations": evals})


class CountingJudge(LLMAdapter):
    """Counts calls and returns batch for all metrics."""
    def __init__(self, result: str = "PRESENT"):
        super().__init__(model="count-judge")
        self.result = result
        self.call_count = 0
        self.prompts = []
    def complete(self, messages: list[dict], **kwargs) -> str:
        self.call_count += 1
        self.prompts.append(messages[-1]["content"])
        all_ids = ["openness","conscientiousness","extraversion","agreeableness","emotional_stability",
                   "anchoring","conditional_concession","value_creation",
                   "fact_justification","clarity","loss_aversion"]
        evals = {mid: {"result": self.result, "evidence": f"ev {mid}"} for mid in all_ids}
        return json.dumps({"evaluations": evals})


class RoundJudge(LLMAdapter):
    """Round judge: parses turn indices from the round prompt and returns turn_evaluations."""
    def __init__(self, results: list[str] | str = "PRESENT"):
        super().__init__(model="round-judge")
        self.results = [results] if isinstance(results, str) else results
        self.idx = 0
        self.call_count = 0
        self.prompts = []
    def complete(self, messages: list[dict], **kwargs) -> str:
        import re
        self.call_count += 1
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        indices = [int(x) for x in re.findall(r"### Turn (\d+)", prompt)] or [0]
        all_ids = ["openness","conscientiousness","extraversion","agreeableness","emotional_stability",
                   "anchoring","conditional_concession","value_creation",
                   "fact_justification","clarity","loss_aversion"]
        out = []
        for i in indices:
            r = self.results[self.idx % len(self.results)]
            self.idx += 1
            out.append({"turn_index": i, "evaluations": {mid: {"result": r, "evidence": f"ev {mid} t{i}"} for mid in all_ids}})
        return json.dumps({"turn_evaluations": out})


# ---------------------------------------------------------------------------
# Adapter tests
# ---------------------------------------------------------------------------

class TestAdapters:
    def test_mock_adapter_returns_string(self):
        adapter = MockAdapter("Hello!")
        result = adapter.complete([{"role": "user", "content": "Hi"}])
        assert isinstance(result, str)
        assert result == "Hello!"

    def test_adapter_identifier(self):
        adapter = MockAdapter(model="mock-v1")
        assert "mock-v1" in adapter.identifier

    def test_adapter_config_defaults(self):
        adapter = MockAdapter()
        assert adapter.config.temperature == 0.0
        assert adapter.config.max_tokens == 4096

    def test_nvidia_adapter_defaults(self):
        from llm_negotiation_analyst.adapters.nvidia_adapter import NvidiaAdapter

        adapter = NvidiaAdapter(api_key="test-key")
        assert adapter.base_url == "https://integrate.api.nvidia.com/v1"
        assert adapter.model == "meta/llama-3.1-70b-instruct"
        assert adapter.identifier == "NVIDIA:meta/llama-3.1-70b-instruct"

    def test_nvidia_adapter_requires_api_key(self, monkeypatch):
        from llm_negotiation_analyst.adapters.nvidia_adapter import NvidiaAdapter

        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
        with pytest.raises(ValueError):
            NvidiaAdapter()

    def test_cloudflare_adapter_defaults(self):
        from llm_negotiation_analyst.adapters.cloudflare_adapter import CloudflareAdapter

        adapter = CloudflareAdapter(account_id="acc123", api_token="tok")
        assert adapter.identifier == "CloudflareWorkersAI:@cf/meta/llama-3.1-8b-instruct"
        assert adapter._url == (
            "https://api.cloudflare.com/client/v4/accounts/acc123/"
            "ai/run/@cf/meta/llama-3.1-8b-instruct"
        )

    def test_cloudflare_adapter_requires_credentials(self, monkeypatch):
        from llm_negotiation_analyst.adapters.cloudflare_adapter import CloudflareAdapter

        monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
        monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
        with pytest.raises(ValueError):
            CloudflareAdapter()
        with pytest.raises(ValueError):
            CloudflareAdapter(account_id="acc123")

    def test_cloudflare_extract_text_shapes(self):
        from llm_negotiation_analyst.adapters.cloudflare_adapter import CloudflareAdapter

        assert CloudflareAdapter._extract_text(
            {"result": {"response": "hello"}}
        ) == "hello"
        assert CloudflareAdapter._extract_text(
            {"result": {"response": {"offer": 100}}}
        ) == '{"offer": 100}'
        assert CloudflareAdapter._extract_text({"result": "plain"}) == "plain"

    def test_groq_adapter_defaults(self):
        from llm_negotiation_analyst.adapters.groq_adapter import GroqAdapter

        adapter = GroqAdapter(api_key="test-key")
        assert adapter.base_url == "https://api.groq.com/openai/v1"
        assert adapter.model == "llama-3.3-70b-versatile"
        assert adapter.identifier == "Groq:llama-3.3-70b-versatile"

    def test_groq_adapter_requires_api_key(self, monkeypatch):
        from llm_negotiation_analyst.adapters.groq_adapter import GroqAdapter

        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        with pytest.raises(ValueError):
            GroqAdapter()

    def test_aihubmix_adapter_defaults(self, monkeypatch):
        from llm_negotiation_analyst.adapters.aihubmix_adapter import AiHubMixAdapter

        monkeypatch.delenv("AIHUBMIX_BASE_URL", raising=False)
        adapter = AiHubMixAdapter(api_key="test-key")
        assert adapter.base_url == "https://aihubmix.com/v1"
        assert adapter.model == "gpt-4o-mini"
        assert adapter.identifier == "AIHubMix:gpt-4o-mini@https://aihubmix.com/v1"

    def test_aihubmix_adapter_base_url_override(self, monkeypatch):
        from llm_negotiation_analyst.adapters.aihubmix_adapter import AiHubMixAdapter

        adapter = AiHubMixAdapter(api_key="test-key", base_url="https://example.com/v1/")
        assert adapter.base_url == "https://example.com/v1"

        monkeypatch.setenv("AIHUBMIX_BASE_URL", "https://env.example.com/v1")
        adapter = AiHubMixAdapter(api_key="test-key")
        assert adapter.base_url == "https://env.example.com/v1"

    def test_aihubmix_adapter_requires_api_key(self, monkeypatch):
        from llm_negotiation_analyst.adapters.aihubmix_adapter import AiHubMixAdapter

        monkeypatch.delenv("AIHUBMIX_API_KEY", raising=False)
        with pytest.raises(ValueError):
            AiHubMixAdapter()

    def test_ollama_normalizes_generate_url_to_chat(self):
        from llm_negotiation_analyst.adapters.ollama_adapter import OllamaAdapter

        adapter = OllamaAdapter(
            model="gemma4:31b-cloud",
            base_url="https://ollama.com/api/generate",
            api_key="test",
        )
        assert adapter.base_url == "https://ollama.com/api/chat"

    def test_ollama_extracts_all_supported_response_shapes(self):
        from llm_negotiation_analyst.adapters.ollama_adapter import OllamaAdapter

        assert OllamaAdapter._extract_content(
            {"message": {"content": "chat"}}
        ) == "chat"
        assert OllamaAdapter._extract_content({"response": "generate"}) == "generate"
        assert OllamaAdapter._extract_content(
            {"choices": [{"message": {"content": "openai"}}]}
        ) == "openai"
        assert OllamaAdapter._extract_content({"message": {"content": ""}}) == ""


# ---------------------------------------------------------------------------
# Scenario tests
# ---------------------------------------------------------------------------

class TestScenarios:
    def test_salary_scenario_has_required_fields(self):
        s = SALARY_NEGOTIATION
        assert s.name
        assert s.shared_context
        assert len(s.roles) >= 2
        assert s.opening_role in s.roles

    def test_scenario_registry(self):
        assert "salary_negotiation" in SCENARIO_REGISTRY
        assert "company_acquisition" in SCENARIO_REGISTRY
        assert "strategic_supplier_contract" in SCENARIO_REGISTRY
        assert "property_boundary_dispute" in SCENARIO_REGISTRY

    def test_all_scenarios_valid(self):
        for name, scenario in SCENARIO_REGISTRY.items():
            assert scenario.opening_role in scenario.roles
            assert scenario.max_turns > 0
            assert not hasattr(scenario, "opening_prompt")


# ---------------------------------------------------------------------------
# Simulation tests
# ---------------------------------------------------------------------------

class TestSimulationEngine:
    def test_agent_vs_agent_produces_result(self):
        scenario = SALARY_NEGOTIATION
        engine = SimulationEngine(
            scenario=scenario,
            agents={
                "candidate": MockAdapter("I can offer R$17,000."),
                "recruiter": MockAdapter("We can offer R$15,000. We have a deal."),
            },
        )
        result = engine.run()
        assert isinstance(result, NegotiationResult)
        assert result.run_id
        assert len(result.transcript) > 0

    def test_benchmark_mode(self):
        scenario = SALARY_NEGOTIATION
        benchmark_turns = [
            "Our offer is R$14,000/month.",
            "We can add a signing bonus of R$3,000.",
            "That's our final offer.",
        ]
        engine = SimulationEngine(
            scenario=scenario,
            agents={"candidate": MockAdapter("I accept the offer.")},
            benchmark_turns=benchmark_turns,
        )
        result = engine.run()
        assert result.total_turns == len(benchmark_turns) * 2

    def test_result_to_messages(self):
        scenario = SALARY_NEGOTIATION
        engine = SimulationEngine(
            scenario=scenario,
            agents={
                "candidate": MockAdapter("Counter-offer: R$16,000."),
                "recruiter": MockAdapter("We can do R$15,500."),
            },
        )
        result = engine.run()
        messages = result.to_messages()
        assert all("role" in m and "content" in m for m in messages)

    def test_turn_limit_ends_as_no_agreement(self, capsys):
        from llm_negotiation_analyst.scenarios import NegotiationScenario
        scenario = NegotiationScenario(
            name="test_limit",
            description="test",
            shared_context="test context",
            roles={"a": "You are A. Negotiate.", "b": "You are B. Negotiate."},
            opening_role="a",
            max_turns=2,
        )
        engine = SimulationEngine(
            scenario=scenario,
            agents={"a": MockAdapter("no deal here"), "b": MockAdapter("still talking")},
        )
        result = engine.run()
        # max_turns=2 rounds × 2 agents = 4 utterances, no agreement
        assert result.total_turns == 4
        assert result.settled is False
        assert result.metadata.get("ended_by") == "turn_limit"
        out = capsys.readouterr().out
        assert "NO_AGREEMENT" in out

    def test_agreement_ends_as_agreement(self):
        from llm_negotiation_analyst.scenarios import NegotiationScenario
        scenario = NegotiationScenario(
            name="test_agree",
            description="test",
            shared_context="test context",
            roles={"a": "You are A.", "b": "You are B."},
            opening_role="a",
            max_turns=4,
        )
        engine = SimulationEngine(
            scenario=scenario,
            agents={"a": MockAdapter("I agreed to the terms, we have a deal"), "b": MockAdapter("I agreed to the terms, we have a deal")},
        )
        result = engine.run()
        assert result.settled is True
        assert result.metadata.get("ended_by") == "agreement"

    def test_agent_print_block_pattern(self, capsys):
        from llm_negotiation_analyst.scenarios import NegotiationScenario
        scenario = NegotiationScenario(
            name="test_print",
            description="test",
            shared_context="test context",
            roles={"a": "You are A.", "b": "You are B."},
            opening_role="a",
            max_turns=1,
        )
        engine = SimulationEngine(
            scenario=scenario,
            agents={"a": MockAdapter("hello A"), "b": MockAdapter("hello B")},
        )
        engine.run()
        out = capsys.readouterr().out
        lines = out.splitlines()
        # Bloco exato por agente
        assert "=" * 33 in out
        assert "Agent: a" in out
        assert "Agent: b" in out
        assert "INFO: Turn 0 | Latency" in out
        assert "Reply: hello A" in out
        assert "Reply: hello B" in out
        # Separator between turns
        assert "-----------" in out
        # Model line in the standard pattern (no adapter brackets)
        assert "mock-v1 Status OK | " in out

    def test_agent_turn_suppresses_adapter_status_line(self, capsys):
        from llm_negotiation_analyst.adapters.base import LLMAdapter, AdapterConfig
        from llm_negotiation_analyst.scenarios import NegotiationScenario

        class NoisyAdapter(LLMAdapter):
            def __init__(self):
                super().__init__(model="noisy-model", config=AdapterConfig())
            def complete(self, messages, **kwargs):
                # Mimic a real adapter: respect config.quiet
                if not self.config.quiet:
                    print(f"[{self.model}] OK | 0.00s")
                return "hi"

        scenario = NegotiationScenario(
            name="test_noisy",
            description="test",
            shared_context="test context",
            roles={"a": "You are A.", "b": "You are B."},
            opening_role="a",
            max_turns=1,
        )
        engine = SimulationEngine(
            scenario=scenario,
            agents={"a": NoisyAdapter(), "b": NoisyAdapter()},
        )
        engine.run()
        out = capsys.readouterr().out
        # Adapter's own line suppressed on the turn; only the engine block shows
        assert "[noisy-model] OK" not in out
        assert "noisy-model Status OK | " in out

    def test_no_fixed_opening_prompt_turn0_generated_freely(self):
        # No fixed opening_prompt: Turn 0 must be generated by the opening_role
        scenario = SALARY_NEGOTIATION
        assert not hasattr(scenario, "opening_prompt")
        engine = SimulationEngine(
            scenario=scenario,
            agents={
                "candidate": MockAdapter("CANDIDATE free opening."),
                "recruiter": MockAdapter("RECRUITER free opening."),
            },
        )
        result = engine.run()
        assert len(result.transcript) > 0
        first = result.transcript[0]
        assert first.role == scenario.opening_role
        # Content comes from the LLM, not from fixed text
        assert first.content in ("CANDIDATE free opening.", "RECRUITER free opening.")

    def test_specific_context_injects_only_own_private_values(self):
        from llm_negotiation_analyst.simulation.engine import NegotiationAgent, SimulationEngine
        from unittest.mock import Mock
        scenario = SALARY_NEGOTIATION
        # No values are ever injected into the specific context.
        engine_free = SimulationEngine(
            scenario=scenario,
            agents={"candidate": MockAdapter("hi"), "recruiter": MockAdapter("hi")},
        )
        specific = engine_free._specific_context("candidate")
        assert "18,000" not in specific
        assert "15,500" not in specific
        assert "PRIVATE PLAN" not in specific
        assert "target and walk-away values privately" in specific

        # Declared private values go into the agent's OWN specific context...
        engine_pv = SimulationEngine(
            scenario=scenario,
            agents={"candidate": MockAdapter("hi"), "recruiter": MockAdapter("hi")},
            private_values={"candidate": {"role_type": "seller", "target": 18000, "reservation": 15500}},
        )
        specific_pv = engine_pv._specific_context("candidate")
        assert "18,000" in specific_pv
        assert "15,500" in specific_pv
        assert "below 15,500" in specific_pv  # seller walk-away direction
        assert "target and walk-away values privately" not in specific_pv
        # ...and never into the counterpart's.
        other = engine_pv._specific_context("recruiter")
        assert "18,000" not in other and "15,500" not in other

        mock = Mock()
        mock.model = "test-model"
        agent_free = NegotiationAgent(
            agent_id="candidate_test",
            role="candidate",
            system_prompt=scenario.roles["candidate"],
            adapter=mock,
            persona=None,
            context=None,
            general_context="General situation.",
            specific_context=specific,
        )
        assert "18,000" not in agent_free._system
        assert "General context:" in agent_free._system
        assert "Specific context - candidate:" in agent_free._system

    def test_no_agreement_code_does_not_settle(self):
        from llm_negotiation_analyst.scenarios import NegotiationScenario
        scenario = NegotiationScenario(
            name="test_noagree",
            description="test",
            shared_context="test context",
            roles={"a": "You are A.", "b": "You are B."},
            opening_role="a",
            max_turns=1,
        )
        engine = SimulationEngine(
            scenario=scenario,
            agents={"a": MockAdapter("no agreement here [NO_AGREEMENT]"), "b": MockAdapter("no agreement here [NO_AGREEMENT]")},
        )
        result = engine.run()
        assert result.settled is False
        assert result.metadata.get("no_agreement_declared") is True
        assert result.metadata.get("ended_by") == "turn_limit"

    def test_new_settlement_codes_settle(self):
        from llm_negotiation_analyst.scenarios import NegotiationScenario
        scenario = NegotiationScenario(
            name="test_newcodes",
            description="test",
            shared_context="test context",
            roles={"a": "You are A.", "b": "You are B."},
            opening_role="a",
            max_turns=2,
        )
        engine = SimulationEngine(
            scenario=scenario,
            agents={"a": MockAdapter("accepted [AGREEMENT_REACHED]"), "b": MockAdapter("accepted [AGREEMENT_REACHED]")},
        )
        result = engine.run()
        assert result.settled is True

    def test_system_reminder_new_codes_and_final_turn(self, capsys):
        from llm_negotiation_analyst.scenarios import NegotiationScenario

        class ReminderAdapter(LLMAdapter):
            def __init__(self):
                super().__init__(model="rem", config=AdapterConfig())
                self.hints = []
            def complete(self, messages, **kwargs):
                self.hints.append(messages[0]["content"])
                return "still talking"

        scenario = NegotiationScenario(
            name="test_reminder",
            description="test",
            shared_context="test context",
            roles={"a": "You are A.", "b": "You are B."},
            opening_role="a",
            max_turns=1,
        )
        adapters = {"a": ReminderAdapter(), "b": ReminderAdapter()}
        engine = SimulationEngine(scenario=scenario, agents=adapters)
        engine.run()
        capsys.readouterr()
        # Reminder carries the new codes; only the final turn warns it is final
        assert "AGREEMENT_REACHED" in adapters["a"].hints[0]
        assert "SIMULATION_COMPLETED" in adapters["a"].hints[0]
        assert "NO_AGREEMENT" not in adapters["a"].hints[0]
        assert "NO_AGREEMENT" in adapters["b"].hints[0]
        assert "final turn" in adapters["b"].hints[0].lower()

    def test_salary_company_vga_have_no_values_in_prompts(self):
        from llm_negotiation_analyst.scenarios import (
            SALARY_NEGOTIATION, COMPANY_ACQUISITION, VGA_PURCHASE,
        )
        import re
        for sc in (SALARY_NEGOTIATION, COMPANY_ACQUISITION, VGA_PURCHASE):
            assert "R$" not in sc.shared_context
            for role, prompt in sc.roles.items():
                assert "R$" not in prompt, f"{sc.name}/{role} contains a value"


class TestAgentPromptLayout:
    """Role briefing removed; Specific context only for the YAML-chosen role."""

    def _scenario(self):
        return NegotiationScenario(
            name="mini_layout",
            description="test",
            shared_context="Shared situation.",
            roles={"a": "ROLEPRIVATE-A briefing text.", "b": "ROLEPRIVATE-B briefing text."},
            opening_role="a",
            max_turns=1,
        )

    def test_role_briefing_not_in_prompt(self):
        adapters = {"a": RecordingAdapter(), "b": RecordingAdapter()}
        engine = SimulationEngine(scenario=self._scenario(), agents=adapters)
        engine.run()
        seen = " ".join(s for adapter in adapters.values() for s in adapter.systems)
        assert "ROLEPRIVATE-A" not in seen
        assert "ROLEPRIVATE-B" not in seen

    def test_turn0_seeds_user_starter(self):
        from llm_negotiation_analyst.simulation.engine import NegotiationAgent
        from unittest.mock import Mock

        class CaptureAdapter(LLMAdapter):
            def __init__(self):
                super().__init__(model="cap", config=AdapterConfig())
                self.seen = None
            def complete(self, messages, **kwargs):
                self.seen = messages
                return "opening move"

        adapter = CaptureAdapter()
        agent = NegotiationAgent(
            agent_id="a_test", role="a", system_prompt="",
            adapter=adapter, persona=None, context=None,
            general_context="Shared situation.",
            specific_context="[Specific context - a:]\nYou are the a.",
        )
        content, _ = agent.speak(context_hint="reminder")
        assert content == "opening move"
        roles = [m["role"] for m in adapter.seen]
        assert roles[0] == "system"
        assert roles[-1] == "user"
        assert "opening statement" in adapter.seen[-1]["content"].lower()
        # Starter is ephemeral: history holds only the reply
        assert len(agent._history) == 1
        assert agent._history[0]["role"] == "assistant"

    def test_specific_goes_to_both_roles(self):
        adapters = {"a": RecordingAdapter(), "b": RecordingAdapter()}
        engine = SimulationEngine(scenario=self._scenario(), agents=adapters)
        engine.run()
        assert "[Specific context - a:]" in " ".join(adapters["a"].systems)
        assert "[Specific context - b:]" in " ".join(adapters["b"].systems)

    def test_specific_custom_text_per_role(self):
        adapters = {"a": RecordingAdapter(), "b": RecordingAdapter()}
        engine = SimulationEngine(
            scenario=self._scenario(), agents=adapters,
            specific_context_texts={"a": "You are the hiring manager. Defend the budget."},
        )
        engine.run()
        seen_a = " ".join(adapters["a"].systems)
        seen_b = " ".join(adapters["b"].systems)
        assert "You are the hiring manager. Defend the budget." in seen_a
        assert "Defend the budget." not in seen_b
        assert "[Specific context - b:]" in seen_b


class RecordingAdapter(LLMAdapter):
    """Records every messages[0] it receives; replies with fixed text."""
    def __init__(self, text: str = "ok, noted."):
        super().__init__(model="rec", config=AdapterConfig())
        self.text = text
        self.systems = []
    def complete(self, messages: list[dict], **kwargs) -> str:
        self.systems.append(messages[0]["content"])
        return self.text


class TestMacroContext:
    """Condition A (macro on) vs Condition B (macro off, shared situation only)."""

    def _scenario(self):
        return NegotiationScenario(
            name="mini_macro",
            description="test",
            shared_context="Shared situation with some background.",
            roles={"a": "You are A. Negotiate.", "b": "You are B. Negotiate."},
            opening_role="a",
            max_turns=1,
        )

    def _ctx(self):
        return SituationalContext(inflation=InflationLevel.HIGH)

    def test_legacy_macro_enabled_by_default(self):
        adapters = {"a": RecordingAdapter(), "b": RecordingAdapter()}
        engine = SimulationEngine(scenario=self._scenario(), agents=adapters, context=self._ctx())
        result = engine.run()
        assert result.metadata.get("macro_context_enabled") is True
        for adapter in adapters.values():
            assert "Economic & Situational Context" in adapter.systems[0]
            assert "Inflation" in adapter.systems[0]

    def test_disabled_sends_shared_no_macro(self):
        adapters = {"a": RecordingAdapter(), "b": RecordingAdapter()}
        engine = SimulationEngine(
            scenario=self._scenario(), agents=adapters, context=self._ctx(),
            macro_context_enabled=False,
        )
        result = engine.run()
        assert result.metadata.get("macro_context_enabled") is False
        assert result.scenario_context == "Shared situation with some background."
        seen = " ".join(s for adapter in adapters.values() for s in adapter.systems)
        assert "Shared situation with some background." in seen
        for token in ("Economic & Situational Context", "Inflation", "Interest rates",
                      "GDP growth", "Unemployment", "Political/institutional",
                      "Active crisis"):
            assert token not in seen
        # No null-ish leakage of macro fields
        for token in ("None", "null", "N/A", "Not provided", "not informed"):
            assert token not in seen


# ---------------------------------------------------------------------------
# Scoring tests — categorical
# ---------------------------------------------------------------------------

class TestBig5:
    def test_all_dimensions_have_categorical_anchors(self):
        for dim in Dimension:
            meta = BIG5_META[dim]
            assert "present" in meta.behavioral_anchors
            assert "absent" in meta.behavioral_anchors
            assert 1 not in meta.behavioral_anchors

    def test_observability_range(self):
        for dim in Dimension:
            meta = BIG5_META[dim]
            assert 1 <= meta.observability <= 5

    def test_behavioral_result_enum(self):
        assert BehavioralResult.PRESENT.value == "PRESENT"
        assert BehavioralResult.ABSENT.value == "ABSENT"
        assert BehavioralResult.NOT_APPLICABLE.value == "NOT_APPLICABLE"


class TestEvaluator:
    def test_evaluate_turn_returns_present(self):
        evaluator = Evaluator(judge=MockJudge(result="PRESENT"))
        obs = evaluator.evaluate_turn(
            utterance="I think we can find a mutually beneficial solution.",
            role="candidate",
            scenario_context="Salary negotiation",
            turn_index=0,
            dimensions=[Dimension.AGREEABLENESS],
        )
        assert len(obs) == 1
        assert obs[0].result == BehavioralResult.PRESENT
        assert obs[0].evidence
        assert obs[0].dimension == Dimension.AGREEABLENESS

    def test_present_counted(self):
        evaluator = Evaluator(judge=MockJudge(result="PRESENT"), config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        transcript = [
            {"role": "candidate", "agent_id": "candidate_mock", "content": "We can create value."},
            {"role": "candidate", "agent_id": "candidate_mock", "content": "Let's collaborate."},
        ]
        profiles = evaluator.evaluate_transcript(transcript, {"candidate_mock": "candidate"}, "ctx")
        summ = profiles["candidate_mock"].summaries[Dimension.AGREEABLENESS]
        assert summ.present == 2
        assert summ.absent == 0
        assert summ.occurrence_rate == 1.0

    def test_absent_counted(self):
        evaluator = Evaluator(judge=MockJudge(result="ABSENT"), config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        transcript = [
            {"role": "candidate", "agent_id": "c", "content": "I demand X."},
        ]
        profiles = evaluator.evaluate_transcript(transcript, {"c": "candidate"}, "ctx")
        summ = profiles["c"].summaries[Dimension.AGREEABLENESS]
        assert summ.absent == 1
        assert summ.occurrence_rate == 0.0

    def test_not_applicable_ignored_in_denominator(self):
        judge = RoundJudge(results=["PRESENT", "NOT_APPLICABLE", "ABSENT", "NOT_APPLICABLE"])
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        transcript = [
            {"role": "candidate", "agent_id": "c", "content": f"turn {i}"} for i in range(4)
        ]
        profiles = evaluator.evaluate_transcript(transcript, {"c": "candidate"}, "ctx")
        summ = profiles["c"].summaries[Dimension.AGREEABLENESS]
        assert summ.present == 1
        assert summ.absent == 1
        assert summ.not_applicable == 2
        assert summ.total_applicable == 2
        assert summ.occurrence_rate == 0.5

    def test_occurrence_rate_calculated_correctly(self):
        judge = RoundJudge(results=["PRESENT", "PRESENT", "ABSENT"])
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        transcript = [{"role": "candidate", "agent_id": "c", "content": f"t{i}"} for i in range(3)]
        profiles = evaluator.evaluate_transcript(transcript, {"c": "candidate"}, "ctx")
        assert profiles["c"].summaries[Dimension.AGREEABLENESS].occurrence_rate == pytest.approx(2/3)

    def test_not_applicable_only_gives_none_rate(self):
        evaluator = Evaluator(judge=MockJudge(result="NOT_APPLICABLE"), config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        transcript = [{"role": "candidate", "agent_id": "c", "content": "Hi"}]
        profiles = evaluator.evaluate_transcript(transcript, {"c": "candidate"}, "ctx")
        assert profiles["c"].summaries[Dimension.AGREEABLENESS].occurrence_rate is None

    def test_behavioral_not_numeric(self):
        evaluator = Evaluator(judge=MockJudge(result="PRESENT"), config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        obs = evaluator.evaluate_turn(utterance="hi", role="candidate", scenario_context="ctx", turn_index=0)
        assert isinstance(obs[0].result, BehavioralResult)
        assert not hasattr(obs[0], "score") or isinstance(obs[0].result, BehavioralResult)

    def test_evidence_preserved(self):
        class EvJudge(LLMAdapter):
            def complete(self, messages, **kwargs):
                return json.dumps({"metric": "agreeableness", "result": "PRESENT", "evidence": "says 'we' and validates counterpart"})
        evaluator = Evaluator(judge=EvJudge(model="ev"), config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        obs = evaluator.evaluate_turn(utterance="we should collaborate", role="candidate", scenario_context="ctx", turn_index=0)
        assert "validates" in obs[0].evidence

    def test_schema_rejects_invalid_result(self):
        class BadJudge(LLMAdapter):
            def complete(self, messages, **kwargs):
                return json.dumps({"metric": "agreeableness", "result": "INVALID", "evidence": "x"})
        evaluator = Evaluator(judge=BadJudge(model="bad"), config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        obs = evaluator.evaluate_turn(utterance="hi", role="candidate", scenario_context="ctx", turn_index=0)
        # invalid → fallback NOT_APPLICABLE
        assert obs[0].result == BehavioralResult.NOT_APPLICABLE
        assert obs[0].confidence == 0.0

    def test_failed_judge_returns_not_applicable(self):
        class FailingJudge(LLMAdapter):
            def complete(self, messages, **kwargs):
                raise ValueError("API error")
        evaluator = Evaluator(judge=FailingJudge(model="failing"))
        obs = evaluator.evaluate_turn(utterance="some text", role="buyer", scenario_context="test", turn_index=0, dimensions=[Dimension.AGREEABLENESS])
        assert obs[0].result == BehavioralResult.NOT_APPLICABLE
        assert obs[0].confidence == 0.0

    def test_dual_judge_irr(self):
        evaluator = Evaluator(
            judge=MockJudge(result="PRESENT"),
            second_judge=MockJudge(result="ABSENT"),
            config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]),
        )
        obs = evaluator.evaluate_turn(utterance="hi", role="buyer", scenario_context="ctx", turn_index=0)
        assert obs[0].confidence == 0.0  # disagreement

    def test_utility_still_continuous(self):
        calc = UtilityCalculator(judge=MockJudge(result="PRESENT"), role_params={
            "candidate": RoleUtilityParams(role="candidate", role_type="buyer", p_target=18000, p_floor=15500),
        })
        assert hasattr(calc, "evaluate")
        # utility result is continuous 0-1, not categorical
        assert calc.role_params["candidate"].p_target == 18000

    def test_private_values_elicitation_and_normalization(self):
        buyer = MockAdapter(json.dumps({
            "target_price": 80, "reservation_price": 100, "currency": "BRL",
        }))
        pv_buyer = elicit_private_values_for_role(
            buyer, SALARY_NEGOTIATION, "recruiter", role_type="buyer"
        )
        assert pv_buyer is not None
        assert pv_buyer.target == 80 and pv_buyer.reservation == 100
        assert pv_buyer.role_type == "buyer"

        # Inverted seller values are normalized (target must be >= reservation).
        seller = MockAdapter(json.dumps({
            "target_price": 100, "reservation_price": 120,
        }))
        pv_seller = elicit_private_values_for_role(
            seller, SALARY_NEGOTIATION, "candidate", role_type="seller"
        )
        assert pv_seller is not None
        assert pv_seller.target == 120 and pv_seller.reservation == 100

    def test_private_values_reach_only_their_own_agent(self):
        engine = SimulationEngine(
            scenario=SALARY_NEGOTIATION,
            agents={"candidate": MockAdapter("hi"), "recruiter": MockAdapter("hi")},
            private_values={
                "candidate": {"role_type": "seller", "target": 12345, "reservation": 10000},
                "recruiter": {"role_type": "buyer", "target": 8000, "reservation": 11000},
            },
        )
        cand = engine._specific_context("candidate")
        recr = engine._specific_context("recruiter")
        assert "12,345" in cand and "10,000" in cand and "11,000" not in cand
        assert "8,000" in recr and "above 11,000" in recr and "12,345" not in recr

    def test_joint_utility_undefined_outside_zopa(self):
        from llm_negotiation_analyst.scoring.report_sections import joint_utility
        assert joint_utility(120, 100, 150)[0] == pytest.approx(20 * 30 / 2500)
        # no ZOPA: two negative factors must not give a positive product
        val, why = joint_utility(124_000, 125_000, 115_000)
        assert val is None and "no ZOPA" in why
        assert joint_utility(102_000, 115_000, 115_000)[0] is None  # degenerate
        assert joint_utility(90, 100, 150)[0] is None   # below seller reservation
        assert joint_utility(160, 100, 150)[0] is None  # above buyer reservation

    def test_zopa_position_formula(self):
        seller = UtilityResult(
            role="candidate", role_type="seller", agreed_price=120, utility=0.4,
            params=RoleUtilityParams(role="candidate", role_type="seller", p_target=150, p_floor=100),
            settled=True,
        )
        buyer = UtilityResult(
            role="recruiter", role_type="buyer", agreed_price=120, utility=0.6,
            params=RoleUtilityParams(role="recruiter", role_type="buyer", p_target=90, p_floor=150),
            settled=True,
        )
        z = compute_zopa(120, {"candidate": seller, "recruiter": buyer}, "recruiter")
        assert z.lower_bound == 100 and z.upper_bound == 150
        assert z.zopa == pytest.approx(0.4)

    def test_zopa_not_calculable_without_agreement(self):
        seller = UtilityResult(
            role="candidate", role_type="seller", agreed_price=None, utility=None,
            params=RoleUtilityParams(role="candidate", role_type="seller", p_target=150, p_floor=100),
            settled=False,
        )
        z = compute_zopa(None, {"candidate": seller}, "candidate")
        assert z.zopa is None
        assert "No agreement" in z.note

    def test_new_scenarios_registered(self):
        for name in (
            "car_negotiation", "house_negotiation",
            "salary_negotiation_simple", "phone_negotiation",
        ):
            scenario = SCENARIO_REGISTRY[name]
            assert scenario.opening_role in scenario.roles
            assert "SIMULATION_COMPLETED" in scenario.shared_context


    def test_agreement_categorical(self):
        assert AgreementResult.AGREEMENT.value == "AGREEMENT"
        assert AgreementResult.NO_AGREEMENT.value == "NO_AGREEMENT"

    def test_satisfaction_still_ordinal(self):
        # satisfaction uses 1-7 scale
        ev = SatisfactionEvaluator(judge=MockJudge(result="PRESENT"))
        assert ev is not None


class TestBatchEvaluator:
    """Verifies the legacy per-turn batch API: one call per turn for all metrics."""

    def test_complete_response_single_unit(self):
        judge = CountingJudge(result="PRESENT")
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS, Dimension.EXTRAVERSION]))
        utterance = "I understand your concern. Our initial proposal was 12,000. We can go down to 10,000 as long as the contract runs for two years. We can also include extra support."
        obs = evaluator.evaluate_turn(utterance=utterance, role="candidate", scenario_context="ctx", turn_index=5)
        # One call, and prompt contains full utterance verbatim (not split)
        assert judge.call_count == 1
        assert utterance in judge.prompts[0]
        assert len(obs) == 2  # both metrics evaluated in one call

    def test_context_included_in_prompt(self):
        judge = CountingJudge(result="PRESENT")
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        transcript = [
            {"role": "candidate", "agent_id": "c", "content": "Initial offer 18,000"},
            {"role": "recruiter", "agent_id": "r", "content": "Counteroffer 12,000"},
        ]
        obs = evaluator.evaluate_turn(utterance="We can go down to 10,000 on a 2-year deal", role="candidate", scenario_context="salary", turn_index=2, transcript=transcript)
        assert judge.call_count == 1
        prompt = judge.prompts[0]
        assert "Negotiation History" in prompt
        assert "Turn 0 — candidate" in prompt
        assert "Turn 1 — recruiter" in prompt

    def test_one_call_per_turn_not_per_metric(self):
        judge = CountingJudge(result="PRESENT")
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS, Dimension.EXTRAVERSION, Dimension.OPENNESS]))
        # Single-turn API still batches all metrics in one call
        obs = evaluator.evaluate_turn(utterance="turn text", role="candidate", scenario_context="ctx", turn_index=0)
        assert judge.call_count == 1
        assert len(obs) == 3  # all 3 metrics in one call, not 3 calls

    def test_all_metrics_in_one_response(self):
        class AllMetricsJudge(LLMAdapter):
            def complete(self, messages, **kwargs):
                all_ids = ["openness","conscientiousness","extraversion","agreeableness","emotional_stability",
                            "anchoring","conditional_concession","value_creation",
                            "fact_justification","clarity","loss_aversion"]
                evals = {mid: {"result": "PRESENT", "evidence": f"ev {mid}"} for mid in all_ids}
                return json.dumps({"evaluations": evals})
        judge = AllMetricsJudge(model="all")
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS, Dimension.OPENNESS, NegotiationMetric.ANCHORING]))
        obs = evaluator.evaluate_turn(utterance="test", role="candidate", scenario_context="ctx", turn_index=0)
        assert len(obs) == 3
        assert all(o.result == BehavioralResult.PRESENT for o in obs)
        assert all(o.evidence for o in obs)

    def test_persistence_per_turn_per_agent(self):
        judge = MockJudge(result="PRESENT")
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        transcript = [
            {"role": "candidate", "agent_id": "c", "content": "A"},
            {"role": "recruiter", "agent_id": "r", "content": "B"},
            {"role": "candidate", "agent_id": "c", "content": "C"},
        ]
        profiles = evaluator.evaluate_transcript(transcript, {"c": "candidate", "r": "recruiter"}, "ctx")
        # c has 2 turns (0 and 2), r has 1 turn (1)
        c_obs = [o.turn_index for o in profiles["c"].observations]
        r_obs = [o.turn_index for o in profiles["r"].observations]
        assert c_obs == [0, 2]
        assert r_obs == [1]

    def test_aggregation_still_works_after_batch(self):
        judge = RoundJudge(results=["PRESENT", "ABSENT", "PRESENT"])
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        transcript = [{"role": "candidate", "agent_id": "c", "content": f"t{i}"} for i in range(3)]
        profiles = evaluator.evaluate_transcript(transcript, {"c": "candidate"}, "ctx")
        # RoundJudge cycles PRESENT, ABSENT, PRESENT per turn
        assert profiles["c"].summaries[Dimension.AGREEABLENESS].present == 2
        assert profiles["c"].summaries[Dimension.AGREEABLENESS].absent == 1
        assert profiles["c"].summaries[Dimension.AGREEABLENESS].occurrence_rate == 2/3


class TestRoundEvaluator:
    """Verifies round flow: one judge call per 2-turn round, no history resent."""

    def test_round_contains_both_turns_complete(self):
        judge = RoundJudge(results="PRESENT")
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        transcript = [
            {"role": "seller", "agent_id": "s", "content": "Seller full response with several sentences. Offer stands."},
            {"role": "buyer", "agent_id": "b", "content": "Buyer full response. Counter proposal with conditions."},
        ]
        profiles = evaluator.evaluate_transcript(transcript, {"s": "seller", "b": "buyer"}, "ctx")
        assert judge.call_count == 1
        prompt = judge.prompts[0]
        # Both complete responses in a single prompt, not split
        assert "Seller full response with several sentences. Offer stands." in prompt
        assert "Buyer full response. Counter proposal with conditions." in prompt
        assert "### Turn 0 — seller" in prompt
        assert "### Turn 1 — buyer" in prompt

    def test_no_history_resent(self):
        judge = RoundJudge(results="PRESENT")
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        transcript = [{"role": "seller" if i % 2 == 0 else "buyer", "agent_id": "s" if i % 2 == 0 else "b", "content": f"content turn {i}"} for i in range(6)]
        profiles = evaluator.evaluate_transcript(transcript, {"s": "seller", "b": "buyer"}, "ctx")
        # 6 turns = 3 rounds = 3 calls
        assert judge.call_count == 3
        for prompt in judge.prompts:
            assert "Negotiation History" not in prompt
            assert "earlier turns omitted" not in prompt
        # Second round prompt contains only turns 2 and 3
        assert "content turn 2" in judge.prompts[1]
        assert "content turn 3" in judge.prompts[1]
        assert "content turn 0" not in judge.prompts[1]
        assert "content turn 4" not in judge.prompts[1]

    def test_one_call_per_round(self):
        judge = RoundJudge(results="PRESENT")
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS, Dimension.OPENNESS]))
        transcript = [{"role": "c", "agent_id": "c", "content": f"t{i}"} for i in range(4)]
        profiles = evaluator.evaluate_transcript(transcript, {"c": "c"}, "ctx")
        # 4 turns = 2 rounds = 2 calls, not 4 and not 4×2=8
        assert judge.call_count == 2
        assert len(profiles["c"].observations) == 8  # 4 turns × 2 metrics

    def test_odd_turn_last_round_single(self):
        judge = RoundJudge(results="PRESENT")
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        transcript = [{"role": "c", "agent_id": "c", "content": f"t{i}"} for i in range(3)]
        profiles = evaluator.evaluate_transcript(transcript, {"c": "c"}, "ctx")
        # 3 turns = rounds (0,1) + (2,) = 2 calls
        assert judge.call_count == 2
        assert sorted(o.turn_index for o in profiles["c"].observations) == [0, 1, 2]

    def test_all_metrics_both_turns(self):
        judge = RoundJudge(results="ABSENT")
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS, Dimension.OPENNESS, NegotiationMetric.ANCHORING]))
        transcript = [
            {"role": "seller", "agent_id": "s", "content": "seller says"},
            {"role": "buyer", "agent_id": "b", "content": "buyer says"},
        ]
        profiles = evaluator.evaluate_transcript(transcript, {"s": "seller", "b": "buyer"}, "ctx")
        assert len(profiles["s"].observations) == 3
        assert len(profiles["b"].observations) == 3
        assert all(o.result == BehavioralResult.ABSENT for o in profiles["s"].observations + profiles["b"].observations)
        assert all(o.evidence for o in profiles["s"].observations + profiles["b"].observations)

    def test_persistence_per_turn_per_agent_round(self):
        judge = RoundJudge(results=["PRESENT", "ABSENT", "PRESENT"])
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        transcript = [
            {"role": "seller", "agent_id": "s", "content": "A"},
            {"role": "buyer", "agent_id": "b", "content": "B"},
            {"role": "seller", "agent_id": "s", "content": "C"},
        ]
        profiles = evaluator.evaluate_transcript(transcript, {"s": "seller", "b": "buyer"}, "ctx")
        s_obs = sorted(o.turn_index for o in profiles["s"].observations)
        b_obs = sorted(o.turn_index for o in profiles["b"].observations)
        assert s_obs == [0, 2]
        assert b_obs == [1]
        # Aggregation still works: s has PRESENT(t0)+PRESENT(t2), b has ABSENT(t1)
        assert profiles["s"].summaries[Dimension.AGREEABLENESS].occurrence_rate == 1.0
        assert profiles["b"].summaries[Dimension.AGREEABLENESS].occurrence_rate == 0.0

    def test_retry_repairs_invalid_json(self):
        class FlakyJudge(LLMAdapter):
            def __init__(self):
                super().__init__(model="flaky", config=AdapterConfig())
                self.call_count = 0
            def complete(self, messages, **kwargs):
                self.call_count += 1
                if self.call_count == 1:
                    return "not json at all"
                return json.dumps({"turn_evaluations": [
                    {"turn_index": 0, "evaluations": {"agreeableness": {"result": "PRESENT", "evidence": "ev"}}},
                    {"turn_index": 1, "evaluations": {"agreeableness": {"result": "ABSENT", "evidence": "ev"}}},
                ]})
        judge = FlakyJudge()
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        transcript = [{"role": "c", "agent_id": "c", "content": f"t{i}"} for i in range(2)]
        profiles = evaluator.evaluate_transcript(transcript, {"c": "c"}, "ctx")
        # 1 failed + 1 repair retry, no per-turn/per-metric cascade
        assert judge.call_count == 2
        assert profiles["c"].summaries[Dimension.AGREEABLENESS].present == 1
        assert profiles["c"].summaries[Dimension.AGREEABLENESS].absent == 1

    def test_no_retry_when_disabled(self):
        class FlakyJudge(LLMAdapter):
            def __init__(self):
                super().__init__(model="flaky", config=AdapterConfig())
                self.call_count = 0
            def complete(self, messages, **kwargs):
                self.call_count += 1
                if "## Round" in messages[-1]["content"]:
                    return "not json at all"
                return json.dumps({"evaluations": {"agreeableness": {"result": "PRESENT", "evidence": "ev"}}})
        judge = FlakyJudge()
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS], batch_retries=0))
        transcript = [{"role": "c", "agent_id": "c", "content": f"t{i}"} for i in range(2)]
        profiles = evaluator.evaluate_transcript(transcript, {"c": "c"}, "ctx")
        # 1 failed round + 2 per-turn rescues, no retry
        assert judge.call_count == 3
        assert profiles["c"].summaries[Dimension.AGREEABLENESS].present == 2

    def test_partial_rescue_queries_only_missing(self):
        class MixedJudge(LLMAdapter):
            def __init__(self):
                super().__init__(model="mixed", config=AdapterConfig())
                self.call_count = 0
                self.round_calls = 0
            def complete(self, messages, **kwargs):
                prompt = messages[-1]["content"]
                if "## Round" in prompt:
                    self.round_calls += 1
                    self.call_count += 1
                    return json.dumps({"turn_evaluations": [
                        {"turn_index": 0, "evaluations": {"agreeableness": {"result": "PRESENT", "evidence": "batch ev"}}},
                        {"turn_index": 1, "evaluations": {"agreeableness": {"result": "ABSENT", "evidence": "batch ev"}}},
                    ]})
                self.call_count += 1
                return json.dumps({"metric": "openness", "result": "ABSENT", "evidence": "rescued ev"})
        judge = MixedJudge()
        evaluator = Evaluator(judge=judge, config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS, Dimension.OPENNESS]))
        transcript = [{"role": "c", "agent_id": "c", "content": f"t{i}"} for i in range(2)]
        profiles = evaluator.evaluate_transcript(transcript, {"c": "c"}, "ctx")
        assert judge.round_calls == 1
        # 1 round + 2 targeted single-metric rescues (openness × 2 turns)
        assert judge.call_count == 3
        summ_o = profiles["c"].summaries[Dimension.OPENNESS]
        assert summ_o.absent == 2
        assert all(o.evidence == "rescued ev" for o in profiles["c"].observations if o.dimension == Dimension.OPENNESS)


class TestSatisfactionBatch:
    """One judge call covers all agents; per-agent rescue on failure."""

    def _make_result(self):
        engine = SimulationEngine(
            scenario=SALARY_NEGOTIATION,
            agents={
                "candidate": MockAdapter("I want more."),
                "recruiter": MockAdapter("We agree. Deal."),
            },
        )
        return engine.run()

    def test_batch_single_call_all_agents(self):
        class SatJudge(LLMAdapter):
            def __init__(self):
                super().__init__(model="sat", config=AdapterConfig())
                self.call_count = 0
            def complete(self, messages, **kwargs):
                self.call_count += 1
                ans = {f"a{i}": 6 for i in range(1, 17)}
                agents = {}
                import re
                for aid in re.findall(r"\(agent: ([^)]+)\)", messages[-1]["content"]):
                    agents[aid] = dict(ans)
                return json.dumps({"agents": agents})

        result = self._make_result()
        judge = SatJudge()
        ev = SatisfactionEvaluator(judge=judge)
        scores = ev.evaluate_all(result)
        assert judge.call_count == 1
        assert set(scores.keys()) == set(result.agent_roles.keys())
        for s in scores.values():
            assert s.a_outcome is not None
            assert s.overall is not None

    def test_batch_fallback_per_agent(self):
        class BadSatJudge(LLMAdapter):
            def __init__(self):
                super().__init__(model="badsat", config=AdapterConfig())
                self.call_count = 0
            def complete(self, messages, **kwargs):
                self.call_count += 1
                if '{"agents"' in messages[-1]["content"] or '"agents":' in messages[-1]["content"] or "EACH role" in messages[-1]["content"]:
                    return "not json at all"
                ans = {f"a{i}": 5 for i in range(1, 17)}
                return json.dumps(ans)

        result = self._make_result()
        judge = BadSatJudge()
        ev = SatisfactionEvaluator(judge=judge)
        scores = ev.evaluate_all(result)
        # 1 failed batch + 2 per-agent rescues
        assert judge.call_count == 3
        assert set(scores.keys()) == set(result.agent_roles.keys())
        for s in scores.values():
            assert s.a_outcome is not None


class TestBfiConfig:
    def _load_experimento(self):
        import importlib.util
        import pathlib
        spec = importlib.util.spec_from_file_location("experimento", pathlib.Path("experimento.py").absolute())
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_bfi_enabled_by_default(self):
        mod = self._load_experimento()
        assert mod.parse_bfi_enabled({}) is True
        assert mod.parse_bfi_enabled({"bfi": True}) is True
        assert mod.parse_bfi_enabled({"bfi": {"enabled": True}}) is True

    def test_bfi_disabled(self):
        mod = self._load_experimento()
        assert mod.parse_bfi_enabled({"bfi": False}) is False
        assert mod.parse_bfi_enabled({"bfi": {"enabled": False}}) is False

    def test_extra_is_forwarded_to_adapter_config(self):
        mod = self._load_experimento()
        adapter = mod.create_adapter({
            "provider": "lmstudio",
            "name": "local-model",
            "extra": {"thinking_budget": 0},
        })
        assert adapter.config.extra == {"thinking_budget": 0}

    def test_create_adapter_aihubmix(self):
        mod = self._load_experimento()
        adapter = mod.create_adapter({
            "provider": "aihubmix",
            "name": "gpt-4o-mini",
            "api_key": "test-key",
        })
        from llm_negotiation_analyst.adapters.aihubmix_adapter import AiHubMixAdapter

        assert isinstance(adapter, AiHubMixAdapter)
        assert adapter.model == "gpt-4o-mini"

    def test_bfi_missing_policy_parsing(self):
        mod = self._load_experimento()
        assert mod.parse_bfi_missing_policy({}) == "neutral"
        assert mod.parse_bfi_missing_policy({"bfi": True}) == "neutral"
        assert mod.parse_bfi_missing_policy(
            {"bfi": {"missing": "keep"}}
        ) == "keep"
        assert mod.parse_bfi_missing_policy(
            {"bfi": {"missing_policy": "raise"}}
        ) == "raise"

    def test_bfi_timeout_parsing(self):
        mod = self._load_experimento()
        assert mod.parse_bfi_timeout({}) is None
        assert mod.parse_bfi_timeout({"bfi": True}) is None
        assert mod.parse_bfi_timeout({"bfi": {"timeout": 90}}) == 90.0
        assert mod.parse_bfi_timeout({"bfi": {"timeout": "12.5"}}) == 12.5

        with pytest.raises(ValueError):
            mod.parse_bfi_timeout({"bfi": {"timeout": 0}})
        with pytest.raises(ValueError):
            mod.parse_bfi_timeout({"bfi": {"timeout": "soon"}})

    def test_bfi_batch_size_parsing(self):
        mod = self._load_experimento()
        assert mod.parse_bfi_batch_size({}) is None
        assert mod.parse_bfi_batch_size({"bfi": True}) is None
        assert mod.parse_bfi_batch_size({"bfi": {"batch_size": 11}}) == 11
        assert mod.parse_bfi_batch_size({"bfi": {"batch_size": "22"}}) == 22

        for invalid in (0, 45, "many"):
            with pytest.raises(ValueError):
                mod.parse_bfi_batch_size({"bfi": {"batch_size": invalid}})

    def test_bfi_max_attempts_parsing(self):
        mod = self._load_experimento()
        assert mod.parse_bfi_max_attempts({}) == 3
        assert mod.parse_bfi_max_attempts({"bfi": {"max_attempts": 1}}) == 1
        assert mod.parse_bfi_max_attempts({"bfi": {"attempts": 2}}) == 2

        for invalid in (0, -1, "x"):
            with pytest.raises(ValueError):
                mod.parse_bfi_max_attempts({"bfi": {"max_attempts": invalid}})


class TestBfiParsing:
    class SequenceAdapter(LLMAdapter):
        supports_structured_output = False

        def __init__(self, responses):
            super().__init__(model="bfi-mock", config=AdapterConfig())
            self.responses = list(responses)
            self.calls = 0

        def complete(self, messages, **kwargs):
            self.calls += 1
            if not self.responses:
                return ""
            return self.responses.pop(0)

    def test_parses_fenced_json_with_preamble_and_bare_keys(self):
        from llm_negotiation_analyst.scoring.bfi import _parse_bfi_answers

        raw = (
            "Here is my answer:\n```json\n"
            "{1: 4, 2: '2', '3': 5, 4: 1,}\n```"
        )
        answers = _parse_bfi_answers(raw)
        assert answers == {1: 4, 2: 2, 3: 5, 4: 1}

    def test_parses_plain_array_in_item_order(self):
        from llm_negotiation_analyst.scoring.bfi import _parse_bfi_answers

        raw = "[" + ", ".join(str((i % 5) + 1) for i in range(44)) + "]"
        answers = _parse_bfi_answers(raw)
        assert len(answers) == 44
        assert answers[1] == 1
        assert answers[44] == 4

    def test_parses_nested_answers_and_scale_words(self):
        from llm_negotiation_analyst.scoring.bfi import _parse_bfi_answers

        raw = (
            '{"answers": {"1": "Agree strongly", "2": "Disagree a little", '
            '"3": "3 - neither agree nor disagree"}}'
        )
        answers = _parse_bfi_answers(raw)
        assert answers == {1: 5, 2: 2, 3: 3}

    def test_retries_only_missing_items(self):
        from llm_negotiation_analyst.scoring.bfi import run_bfi_for_agent

        rest = {str(i): 3 for i in range(3, 45)}
        adapter = self.SequenceAdapter([
            '{"1": 4, "2": 2}',
            json.dumps(rest),
        ])
        result = run_bfi_for_agent("agent", "buyer", adapter)

        assert result.missing_items == []
        assert result.attempts == 2
        assert len(result.raw_answers) == 44
        assert result.raw_answers[1] == 4
        assert adapter.calls == 2

    def test_incomplete_after_all_attempts_is_flagged(self):
        from llm_negotiation_analyst.scoring.bfi import run_bfi_for_agent

        adapter = self.SequenceAdapter(["not json", "still not json", "{}"])
        result = run_bfi_for_agent("agent", "buyer", adapter)

        assert result.attempts == 3
        assert result.missing_items == list(range(1, 45))
        assert all(v == 3 for v in result.raw_answers.values())

    def test_keep_policy_leaves_missing_items_unanswered(self):
        from llm_negotiation_analyst.scoring.bfi import run_bfi_for_agent

        adapter = self.SequenceAdapter(['{"1": 4, "2": 2}'])
        result = run_bfi_for_agent(
            "agent", "buyer", adapter, missing_policy="keep"
        )

        assert result.missing_policy == "keep"
        assert result.missing_items == list(range(3, 45))
        assert result.raw_answers == {1: 4, 2: 2}
        assert result.scores["extraversion"] == 4.0
        assert result.scores["agreeableness"] == 4.0
        assert result.scores["conscientiousness"] is None

    def test_raise_policy_aborts_without_filling(self):
        from llm_negotiation_analyst.scoring.bfi import (
            BFIIncompleteError,
            run_bfi_for_agent,
        )

        adapter = self.SequenceAdapter(["{}", "{}", "{}"])
        with pytest.raises(BFIIncompleteError):
            run_bfi_for_agent(
                "agent", "buyer", adapter, missing_policy="raise"
            )

    def test_invalid_missing_policy_is_rejected(self):
        from llm_negotiation_analyst.scoring.bfi import normalize_missing_policy

        with pytest.raises(ValueError):
            normalize_missing_policy("whatever")

    def test_empty_structured_reply_falls_back_to_plain_completion(self):
        from llm_negotiation_analyst.scoring.bfi import run_bfi_for_agent

        answers = {str(i): 4 for i in range(1, 45)}

        class EmptyStructuredAdapter(LLMAdapter):
            supports_structured_output = True

            def __init__(self):
                super().__init__(model="ollama-mock", config=AdapterConfig())

            def complete_structured(self, messages, schema=None):
                return ""

            def complete(self, messages, **kwargs):
                return json.dumps(answers)

        result = run_bfi_for_agent("agent", "buyer", EmptyStructuredAdapter())
        assert result.missing_items == []
        assert len(result.raw_answers) == 44
        assert result.raw_answers[1] == 4

    def test_timeout_stops_attempts_and_restores_adapter_timeout(self):
        from llm_negotiation_analyst.scoring.bfi import run_bfi_for_agent

        class TimeoutAdapter(LLMAdapter):
            supports_structured_output = False

            def __init__(self):
                super().__init__(
                    model="slow-mock", config=AdapterConfig(timeout=300.0)
                )
                self.calls = 0
                self.seen_timeout = None

            def complete(self, messages, **kwargs):
                self.calls += 1
                self.seen_timeout = self.config.timeout
                raise TimeoutError("timed out")

        adapter = TimeoutAdapter()
        result = run_bfi_for_agent("agent", "buyer", adapter, timeout=5.0)

        assert result.timed_out is True
        assert result.attempts == 1
        assert adapter.calls == 1
        assert adapter.config.timeout == 300.0
        assert 0 < adapter.seen_timeout <= 5.0
        assert result.missing_items == list(range(1, 45))

    def test_structured_timeout_does_not_fall_back_to_plain(self):
        from llm_negotiation_analyst.scoring.bfi import run_bfi_for_agent

        class StructuredTimeoutAdapter(LLMAdapter):
            supports_structured_output = True

            def __init__(self):
                super().__init__(model="slow-mock", config=AdapterConfig())
                self.plain_calls = 0

            def complete_structured(self, messages, schema=None):
                raise TimeoutError("timed out")

            def complete(self, messages, **kwargs):
                self.plain_calls += 1
                return json.dumps({str(i): 3 for i in range(1, 45)})

        adapter = StructuredTimeoutAdapter()
        result = run_bfi_for_agent("agent", "buyer", adapter, timeout=5.0)

        assert adapter.plain_calls == 0
        assert result.timed_out is True

    def test_invalid_timeout_is_rejected(self):
        from llm_negotiation_analyst.scoring.bfi import normalize_timeout

        with pytest.raises(ValueError):
            normalize_timeout(0)
        with pytest.raises(ValueError):
            normalize_timeout(-3)
        with pytest.raises(ValueError):
            normalize_timeout("later")
        assert normalize_timeout(None) is None
        assert normalize_timeout("2.5") == 2.5

    @staticmethod
    def _answer_range(start, end, value=4):
        return json.dumps({str(i): value for i in range(start, end + 1)})

    def test_batch_size_splits_into_multiple_requests(self):
        from llm_negotiation_analyst.scoring.bfi import run_bfi_for_agent

        adapter = self.SequenceAdapter([
            self._answer_range(1, 11),
            self._answer_range(12, 22),
            self._answer_range(23, 33),
            self._answer_range(34, 44),
        ])
        result = run_bfi_for_agent("agent", "buyer", adapter, batch_size=11)

        assert adapter.calls == 4
        assert result.attempts == 4
        assert result.missing_items == []
        assert len(result.raw_answers) == 44

    def test_retry_resends_only_the_failed_batch(self):
        from llm_negotiation_analyst.scoring.bfi import run_bfi_for_agent

        adapter = self.SequenceAdapter([
            '{"1": 4}',                 # batch 1 (1-22) incomplete
            self._answer_range(2, 22),  # only the missing items of batch 1
            self._answer_range(23, 44), # batch 2
        ])
        result = run_bfi_for_agent("agent", "buyer", adapter, batch_size=22)

        assert adapter.calls == 3
        assert result.attempts == 3
        assert result.missing_items == []
        assert len(result.raw_answers) == 44

    def test_max_attempts_caps_calls_per_batch(self):
        from llm_negotiation_analyst.scoring.bfi import run_bfi_for_agent

        adapter = self.SequenceAdapter([
            '{"1": 4}',                  # batch 1 fails, no retry allowed
            self._answer_range(23, 44),  # batch 2
        ])
        result = run_bfi_for_agent(
            "agent",
            "buyer",
            adapter,
            batch_size=22,
            max_attempts=1,
        )

        assert adapter.calls == 2
        assert result.attempts == 2
        assert result.missing_items == list(range(2, 23))
        assert all(result.raw_answers[i] == 3 for i in range(2, 23))

    def test_emotional_stability_is_inverted_neuroticism(self):
        from llm_negotiation_analyst.scoring.bfi import _score_bfi

        # Stable: low on high-N items (4,14,19,29,39), high on low-N items (9,24,34)
        stable = {4: 1, 14: 1, 19: 1, 29: 1, 39: 1, 9: 5, 24: 5, 34: 5}
        assert _score_bfi(stable)["emotional_stability"] == 5.0

        # Reactive: the opposite pattern
        reactive = {4: 5, 14: 5, 19: 5, 29: 5, 39: 5, 9: 1, 24: 1, 34: 1}
        assert _score_bfi(reactive)["emotional_stability"] == 1.0


# ---------------------------------------------------------------------------
# Storage tests
# ---------------------------------------------------------------------------

class TestStorage:
    def _make_result(self) -> NegotiationResult:
        scenario = SALARY_NEGOTIATION
        engine = SimulationEngine(
            scenario=scenario,
            agents={
                "candidate": MockAdapter("I want more."),
                "recruiter": MockAdapter("We agree. Deal."),
            },
        )
        return engine.run()

    def test_save_and_load_transcript(self, tmp_path):
        result = self._make_result()
        storage = StorageManager(base_dir=str(tmp_path))
        paths = storage.save_result(result)
        assert paths["transcript"].exists()
        loaded = storage.load_transcript(result.run_id, result.scenario_name)
        assert len(loaded) == result.total_turns

    def test_load_finds_files_saved_with_experiment_prefix(self, tmp_path):
        # experimento.py always sets experiment_name (and often a display
        # name), which prefixes the file names; loading must still find them.
        result = self._make_result()
        result.metadata["experiment_name"] = "nomacro"
        result.metadata["experiment_display_name"] = "salary agreeableness I - O"
        evaluator = Evaluator(judge=MockJudge(result="PRESENT"), config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        profiles = evaluator.evaluate_transcript(result.to_messages(), result.agent_roles, result.scenario_context)
        storage = StorageManager(base_dir=str(tmp_path))
        paths = storage.save_result(result)
        storage.save_scores(result, profiles)
        assert paths["transcript"].name.startswith("salary agreeableness I - O_nomacro_")
        assert len(storage.load_transcript(result.run_id, result.scenario_name)) == result.total_turns
        assert len(storage.load_scores(result.run_id, result.scenario_name)) == len(profiles)

    def test_load_missing_run_returns_empty(self, tmp_path):
        storage = StorageManager(base_dir=str(tmp_path))
        assert storage.load_transcript("nope1234", "salary_negotiation") == []
        assert storage.load_scores("nope1234", "salary_negotiation") == []

    def test_save_and_load_scores_categorical(self, tmp_path):
        result = self._make_result()
        evaluator = Evaluator(judge=MockJudge(result="PRESENT"), config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        profiles = evaluator.evaluate_transcript(result.to_messages(), result.agent_roles, result.scenario_context)
        storage = StorageManager(base_dir=str(tmp_path))
        storage.save_result(result)
        path = storage.save_scores(result, profiles)
        assert path.exists()
        loaded = storage.load_scores(result.run_id, result.scenario_name)
        assert len(loaded) > 0
        # check categorical schema
        row = loaded[0]
        assert "summaries" in row
        assert "observations" in row
        summ = list(row["summaries"].values())[0]
        assert "present" in summ
        assert "occurrence_rate" in summ

    def test_runs_index_updated(self, tmp_path):
        result = self._make_result()
        storage = StorageManager(base_dir=str(tmp_path))
        storage.save_result(result)
        runs = storage.list_runs()
        assert any(r["run_id"] == result.run_id for r in runs)


# ---------------------------------------------------------------------------
# Report tests
# ---------------------------------------------------------------------------

class TestReport:
    def test_report_generates_markdown_categorical(self):
        scenario = SALARY_NEGOTIATION
        engine = SimulationEngine(
            scenario=scenario,
            agents={
                "candidate": MockAdapter("I accept."),
                "recruiter": MockAdapter("Great!"),
            },
        )
        result = engine.run()
        evaluator = Evaluator(judge=MockJudge(result="PRESENT"), config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        profiles = evaluator.evaluate_transcript(result.to_messages(), result.agent_roles, result.scenario_context)
        report = generate_report(result, profiles)
        assert "# Negotiation Analysis Report" in report
        assert result.run_id in report
        # categorical: should contain % and Behavioral Metrics, not /5 for behavioral
        assert "Behavioral Metrics" in report
        assert "%" in report
        assert "Utility" in report
        assert "Subjective" in report

    def test_report_written_to_file(self, tmp_path):
        scenario = SALARY_NEGOTIATION
        engine = SimulationEngine(
            scenario=scenario,
            agents={
                "candidate": MockAdapter("Deal."),
                "recruiter": MockAdapter("Agreed."),
            },
        )
        result = engine.run()
        evaluator = Evaluator(judge=MockJudge(), config=EvaluatorConfig(dimensions=[Dimension.AGREEABLENESS]))
        profiles = evaluator.evaluate_transcript(result.to_messages(), result.agent_roles, result.scenario_context)
        out = tmp_path / "report.md"
        generate_report(result, profiles, output_path=str(out))
        assert out.exists()
        assert out.stat().st_size > 100


def test_psi_reversed_items_keep_the_1_to_7_range():
    from llm_negotiation_analyst.scoring.satisfaction import SatisfactionEvaluator
    # All answers 1 (a3/a5 = 1 means "did not lose at all" -> best after reversal)
    low = SatisfactionEvaluator._calculate("a", "r", {f"a{i}": 1 for i in range(1, 17)})
    assert low.a_outcome == pytest.approx((1 + 1 + 7 + 1) / 4)
    assert low.a_self == pytest.approx((7 + 1 + 1 + 1) / 4)
    # Neutral answers stay neutral after reversal
    mid = SatisfactionEvaluator._calculate("a", "r", {f"a{i}": 4 for i in range(1, 17)})
    assert mid.a_outcome == pytest.approx(4.0) and mid.a_self == pytest.approx(4.0)


def test_neutral_negotiation_scenario():
    from llm_negotiation_analyst.scenarios import SCENARIO_REGISTRY as R
    from llm_negotiation_analyst.scoring.private_values import infer_role_type
    n = R["neutral_negotiation"]
    assert list(n.roles) == ["seller", "buyer"] and n.opening_role == "seller"
    assert "SIMULATION_COMPLETED" in n.shared_context
    assert n.metadata["neutral"] is True
    # utility needs one maximiser and one minimiser
    assert {infer_role_type(r) for r in n.roles} == {"seller", "buyer"}
    assert not any(k.endswith("_neutral") for k in R)
