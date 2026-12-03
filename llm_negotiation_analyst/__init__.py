"""
llm_negotiation_analyst
========================
A library for studying Big Five personality expression in LLM negotiations.

Quick start — agent-vs-agent:

    from llm_negotiation_analyst import run_negotiation
    from llm_negotiation_analyst.adapters import OpenAIAdapter, OllamaAdapter
    from llm_negotiation_analyst.scenarios import SALARY_NEGOTIATION

    result, profiles, report = run_negotiation(
        scenario=SALARY_NEGOTIATION,
        agents={
            "candidate": OllamaAdapter("llama3.1:8b"),
            "recruiter": OpenAIAdapter("gpt-4o"),
        },
        judge=OpenAIAdapter("gpt-4o"),
        output_dir="results/",
    )
    print(report)
"""

from .adapters import LLMAdapter, OpenAIAdapter, OllamaAdapter, GeminiAdapter
from .adapters.openrouter_adapter import OpenRouterAdapter
from .adapters.nvidia_adapter import NvidiaAdapter
from .adapters.cloudflare_adapter import CloudflareAdapter
from .adapters.groq_adapter import GroqAdapter
from .adapters.aihubmix_adapter import AiHubMixAdapter
from .scenarios import NegotiationScenario, SCENARIO_REGISTRY
from .simulation import SimulationEngine, NegotiationResult
from .scoring import Evaluator, EvaluatorConfig, Dimension, Big5Profile
from .storage import StorageManager
from .report import generate_report


def run_negotiation(
    scenario: NegotiationScenario,
    agents: dict[str, LLMAdapter],
    judge: LLMAdapter,
    output_dir: str = "results",
    evaluator_config=None,
    second_judge=None,
    personas=None,#persona customization
    context=None,#macroeconomic context (SituationalContext); ignored when macro_context_enabled=False
    turn_delay_seconds = 0.0,
    verbose: bool = True,
    use_system_reminder: bool = True,
    tactics=None,
    experiment_name=None,
    experiment_display_name=None,
    private_values=None,
    macro_context_enabled: bool = True,
    specific_context_texts=None,
    guard_config=None,
):
    import logging
    if verbose:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    # Use the YAML experiment_name (file stem) when not provided
    if not experiment_name:
        # try to infer from result later, but pass to engine for metadata
        experiment_name = None

    engine = SimulationEngine(
        scenario=scenario,
        agents=agents,
        personas=personas,
        context=context,
        turn_delay_seconds=turn_delay_seconds,
        use_system_reminder=use_system_reminder,
        tactics=tactics,
        experiment_name=experiment_name,
        experiment_display_name=experiment_display_name,
        private_values=private_values,
        macro_context_enabled=macro_context_enabled,
        specific_context_texts=specific_context_texts,
        guard_config=guard_config,
    )
    result = engine.run()
    # If the engine had no name but the result does, propagate it
    if not experiment_name:
        experiment_name = result.metadata.get("experiment_name")
    if not experiment_display_name:
        experiment_display_name = result.metadata.get("experiment_display_name") or result.metadata.get("experiment_title") or result.metadata.get("yaml_name")

    evaluator = Evaluator(judge=judge, config=evaluator_config, second_judge=second_judge)
    profiles = evaluator.evaluate_transcript(
        transcript=result.to_messages(),
        agent_roles=result.agent_roles,
        scenario_context=result.scenario_context,
    )
    for agent_id, profile in profiles.items():
        profile.model_identifier = result.agents.get(agent_id, agent_id)

    storage = StorageManager(base_dir=output_dir)
    storage.save_result(result)
    storage.save_scores(result, profiles)

    # Filename includes display_name (with spaces) + experiment_name (file stem) when available
    display = experiment_display_name or result.metadata.get("experiment_display_name") or result.metadata.get("experiment_title") or result.metadata.get("yaml_name")
    if display:
        safe_display = "".join(c if c.isalnum() or c in (" ", "-", "_") else "_" for c in str(display)).strip()
        prefix = f"{safe_display}_{experiment_name}_{result.scenario_name}" if experiment_name else f"{safe_display}_{result.scenario_name}"
    else:
        prefix = f"{experiment_name}_{result.scenario_name}" if experiment_name else result.scenario_name
    report_path = f"{output_dir}/{prefix}_{result.run_id}_report.md"
    report_md = generate_report(result, profiles, output_path=report_path)
    return result, profiles, report_md


def run_benchmark(
    scenario: NegotiationScenario,
    agent_role: str,
    agent_adapter: LLMAdapter,
    benchmark_turns: list,
    judge: LLMAdapter,
    output_dir: str = "results",
    evaluator_config=None,
    verbose: bool = True,
):
    import logging
    if verbose:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    engine = SimulationEngine(
        scenario=scenario,
        agents={agent_role: agent_adapter},
        benchmark_turns=benchmark_turns,
    )
    result = engine.run()

    evaluator = Evaluator(judge=judge, config=evaluator_config)
    profiles = evaluator.evaluate_transcript(
        transcript=result.to_messages(),
        agent_roles=result.agent_roles,
        scenario_context=result.scenario_context,
    )
    for agent_id, profile in profiles.items():
        profile.model_identifier = result.agents.get(agent_id, agent_id)

    storage = StorageManager(base_dir=output_dir)
    storage.save_result(result)
    storage.save_scores(result, profiles)

    report_path = f"{output_dir}/{result.scenario_name}_{result.run_id}_report.md"
    report_md = generate_report(result, profiles, output_path=report_path)
    return result, profiles, report_md
