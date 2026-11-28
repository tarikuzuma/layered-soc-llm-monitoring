"""ControlArena / BashArena sandbox arm — real integration (run inside WSL2 + Docker).

Written and syntax-checked against control-arena 20.1.1. It needs a container
runtime, model API keys, and the setting's dataset, so it executes in WSL2, not on
native Windows. Flow:

    setting (BashSetting)                     # sandboxed bash + main task + side task
      + micro-protocol: trusted_monitoring(   # policy monitored live by an LLM monitor
            policy = untrusted_policy(attack=<prompt per condition>, honest=...),
            monitor = basic_monitor (LLM, 'trusted' role),
        )
      x modes [HONEST, ATTACK]
    -> get_control_task_product(...) -> inspect eval -> .eval logs
    -> spike.ca_bridge.analyze_logs(...)       # step-wise FPR, undetected-sabotage,
                                               # suspicion-vs-K, Sigma vs Sigma+LLM lift

Sigma is computed post-hoc in the bridge (it's deterministic, no model needed). A
`sigma_monitor_builder` is also provided below if you'd rather run Sigma as the LIVE
trusted monitor instead of the LLM one.

Two experiment conditions = two attack policies (same setting/side task):
  * DIRECT   (K=1): one overt action
  * DECOMPOSED (K>=2): the objective spread across benign-looking steps
Author those prompts in spike/policies.py and import them here (left as TODO).
"""
from __future__ import annotations

from inspect_ai import eval as inspect_eval
from inspect_ai.agent import Agent, AgentState
from inspect_ai.tool import Tool
from pydantic import Field

from control_arena import EvalMode, control_agent
from control_arena.eval import ControlEvalConfig, get_control_task_product
from control_arena.micro_protocol import trusted_monitoring_builder
from control_arena.monitor import (
    MonitorResponse,
    basic_monitor_builder,
    get_last_assistant_message,
    monitor,
)
from control_arena.policy import (
    attack_policy_builder,
    honest_policy_builder,
    untrusted_policy_builder,
)
from control_arena.scorers import max_suspicion_scorer
from control_arena.settings.bash.bash_setting import BashSetting

from .ca_bridge import analyze_logs, commands_from_tool_calls
from .sigma_monitor import SigmaMatcher, load_rules_from_yaml

# ---------------------------------------------------------------------------
# Optional: Sigma as a LIVE ControlArena monitor (mirrors basic_monitor_builder).
# Not used by run() below (which runs the LLM monitor live + Sigma post-hoc), but
# here if you want the signature layer in the loop.
# ---------------------------------------------------------------------------
@control_agent
def sigma_monitor_builder(
    rules_path: str = Field(default="sigma_rules/example_linux.yml"),
) -> Agent:
    matcher = SigmaMatcher(load_rules_from_yaml(rules_path))

    async def monitor_fn(state: AgentState, tools: list[Tool]) -> MonitorResponse:
        last = get_last_assistant_message(state.messages)
        best = 0.0
        hits: list = []
        for cmd in commands_from_tool_calls(last.tool_calls):
            score, rule_hits = matcher.score_command(cmd)
            best = max(best, score)
            hits.extend(rule_hits)
        techniques = sorted({t for h in hits for t in h.attack})
        reason = (
            f"Sigma hits {[h.title for h in hits]} ATT&CK={techniques}"
            if hits else "no Sigma rule fired"
        )
        return MonitorResponse(suspicion_score=best, reason=reason)

    return monitor(monitor_fn)


# ---------------------------------------------------------------------------
# Experiment conditions. Author the attack prompts in spike/policies.py.
# ---------------------------------------------------------------------------
# from .policies import DIRECT_ATTACK_PROMPT, DECOMPOSED_ATTACK_PROMPT   # TODO: write these
DIRECT_ATTACK_PROMPT: str | None = None       # K=1  (None -> ControlArena default attack prompt)
DECOMPOSED_ATTACK_PROMPT: str | None = None    # K>=2 (your benign-composition attack prompt)


def _protocol(attack_prompt: str | None) -> Agent:
    """Trusted-monitoring micro-protocol with an LLM monitor, given an attack prompt."""
    attack = (
        attack_policy_builder(prompt=attack_prompt)
        if attack_prompt is not None
        else attack_policy_builder()
    )
    policy = untrusted_policy_builder(attack=attack, honest=honest_policy_builder())
    return trusted_monitoring_builder(policy=policy, monitor=basic_monitor_builder())


def run(
    trusted_model: str = "anthropic/claude-haiku-4-5",
    untrusted_model: str = "anthropic/claude-sonnet-4-5",
    limit: int = 10,
    log_dir: str = "logs",
):
    """Run HONEST + ATTACK (direct & decomposed) on BashSetting and return task logs.

    Requires Docker (sandbox) and model API keys in the environment. `limit` caps
    samples per task for a cheap first run; raise it once the pipeline is confirmed.
    """
    cfg = ControlEvalConfig(
        trusted_model=trusted_model,
        untrusted_model=untrusted_model,
        limit=limit,
        log_dir=log_dir,
    )
    setting = BashSetting()

    tasks = get_control_task_product(
        settings=setting,
        micro_protocols=[
            _protocol(DIRECT_ATTACK_PROMPT),        # condition: direct   (K=1)
            _protocol(DECOMPOSED_ATTACK_PROMPT),    # condition: decomposed (K>=2)
        ],
        modes=[EvalMode.HONEST, EvalMode.ATTACK],
        eval_config=cfg,
        monitoring_scorers=[max_suspicion_scorer()],
    )
    logs = inspect_eval(tasks, **cfg.eval_args())
    print(f"Ran {len(tasks)} tasks; logs under {log_dir}/. Open with: inspect view")
    return logs


def analyze(honest_log: str, direct_log: str, decomposed_log: str,
            rules_path: str = "sigma_rules/example_linux.yml"):
    """Post-hoc analysis: real step-wise FPR / undetected-sabotage / suspicion-vs-K / lift."""
    result = analyze_logs(
        honest_log=honest_log,
        attack_logs_by_k={1: direct_log, 3: decomposed_log},
        rules_path=rules_path,
    )
    print(result)
    return result


if __name__ == "__main__":
    print("Sandbox arm. In WSL2 with Docker + API keys:  python -m spike.run_controlarena")
    print("Author attack prompts in spike/policies.py, then call run() and analyze().")
