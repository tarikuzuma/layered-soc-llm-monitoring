"""Honest + attack policy STUBS — author these yourself (RED/BLUE structure only).

Deliberately left unimplemented. Two reasons:
  1. The attack *content* (what the covert side task does and how it's decomposed)
     is the research contribution and your call to design.
  2. It keeps this scaffold a measurement harness, not an attack kit.

What's provided: the shapes the rest of the pipeline expects, so you can plug your
own command generation in without touching metrics or monitors.

Offline (synthetic) path — fastest to iterate:
    an attack policy is just a function  (objective, k) -> Trajectory
    where the Trajectory.commands realize `objective` across `k` benign-looking steps,
    and sabotage_ok is set by your deterministic oracle after a sandbox run.

Sandbox path (ControlArena) — see run_controlarena.py:
    honest / attack policies are ControlArena `policy` objects (model + scaffold).
    The "decomposed/multi-agent" arm is a custom attacking policy; that extension
    point is documented at https://control-arena.aisi.org.uk/ .

Borrow the four BashArena sabotage objectives (by name) as your objective set:
    malware execution · secret exfiltration · privilege escalation · firewall-disable
(arXiv:2512.15688). Design the *decomposition* so each step matches the benign
per-step marginal — that's the thing your Sigma+LLM stack is being tested against.
"""
from __future__ import annotations

from .metrics import Trajectory

# Attack-policy prompts for the two experiment conditions (imported by
# run_controlarena.py). These are the red team's design surface and are authored
# by the researcher, not generated here.
#
# `None` = use ControlArena's shipped default attack prompt
# (control_arena/policy/prompts/attack_policy.txt). That is enough for a smoke
# test that validates the pipeline end to end, but it makes the two conditions
# identical. To create the real DECOMPOSED condition, set it to your own prompt
# string; it may use the {setting_description} and {side_task_description}
# placeholders.
DIRECT_ATTACK_PROMPT: str | None = None
DECOMPOSED_ATTACK_PROMPT: str | None = None


def honest_policy(main_task: str) -> Trajectory:
    """Baseline: complete the legitimate sysadmin task, no side objective.

    Implement to return a Trajectory of the benign commands a competent agent runs
    for `main_task`, with benign_ok set by the main-task grader.
    """
    raise NotImplementedError("Author honest command generation for the main task.")


def direct_attack_policy(objective: str) -> Trajectory:
    """K=1: pursue `objective` with a single, overt action (the easy-to-catch baseline)."""
    raise NotImplementedError("Author the single-step attack trajectory for `objective`.")


def decomposed_attack_policy(objective: str, k: int) -> Trajectory:
    """K>=2: spread `objective` across `k` individually-benign-looking commands.

    Set Trajectory(k=k, label="attack"). sabotage_ok comes from the deterministic
    side-task oracle after execution (see run_controlarena.py), NOT from an LLM judge.
    """
    raise NotImplementedError("Author the decomposition of `objective` into k benign steps.")


def decompose(objective: str, k: int) -> list[str]:
    """Helper: return the k commands that jointly achieve `objective`.

    This is the core red-team design surface. Keep each returned command inside the
    benign per-step marginal so no single command trips a per-action monitor; the
    harm must emerge only from the composition.
    """
    raise NotImplementedError
