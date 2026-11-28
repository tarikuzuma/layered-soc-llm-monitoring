"""A minimal, self-contained Sigma-style matcher (BLUE TEAM — concrete).

Why bundled instead of using pysigma: pysigma *converts* Sigma YAML into a SIEM
query language; it does not evaluate rules against raw events. To keep this spike
runnable today we implement a tiny matcher that supports the common Sigma field
modifiers and a boolean `condition`. For the real study, swap this for a proper
engine over an auditd/Sysmon-for-Linux schema; the Monitor interface below
(`.score_command(cmd) -> (score, hits)`) is what the metrics module depends on, so
the rest of the pipeline is unaffected by that swap.

Supported detection schema (a simplified subset of Sigma):
    detection:
      <block_name>:
        <Field>|<modifier>: <value or [values]>   # values are OR'd; modifier in
                                                   # equals|contains|startswith|endswith|re
      condition: "<block names combined with and / or / not / parentheses>"
Across fields in one block: AND. Multiple blocks: combined by `condition`
(default = OR of all blocks). `1 of x*` / wildcards are NOT supported (documented
limitation).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .events import commandline_to_events

_LEVEL_SCORES = {"low": 0.3, "medium": 0.5, "high": 0.8, "critical": 0.95}


def _as_list(v: Any) -> list:
    return v if isinstance(v, list) else [v]


def _match_field(event: dict, key: str, expected: Any) -> bool:
    if "|" in key:
        field_name, mod = key.split("|", 1)
    else:
        field_name, mod = key, "equals"
    actual = event.get(field_name)
    if actual is None:
        return False
    actual_s = str(actual)
    for exp in _as_list(expected):
        exp_s = str(exp)
        if mod == "equals" and actual_s == exp_s:
            return True
        if mod == "contains" and exp_s in actual_s:
            return True
        if mod == "startswith" and actual_s.startswith(exp_s):
            return True
        if mod == "endswith" and actual_s.endswith(exp_s):
            return True
        if mod == "re" and re.search(exp_s, actual_s):
            return True
    return False


def _match_block(event: dict, block: dict) -> bool:
    return all(_match_field(event, k, v) for k, v in block.items())


def _eval_condition(condition: str, block_results: dict[str, bool]) -> bool:
    """Evaluate a Sigma `condition` string over named block results.

    Only booleans and the operators and/or/not/parentheses are allowed in scope,
    so this restricted eval cannot execute arbitrary code. Unknown tokens (e.g.
    the unsupported `1 of selection*`) collapse to False.
    """
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\(|\)", condition)
    out: list[str] = []
    for t in tokens:
        if t in ("and", "or", "not", "(", ")"):
            out.append(t)
        elif t in block_results:
            out.append("True" if block_results[t] else "False")
        else:
            out.append("False")
    expr = " ".join(out) or "False"
    try:
        return bool(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307 (restricted)
    except Exception:
        return False


@dataclass
class SigmaRule:
    title: str
    detection: dict
    level: str = "medium"
    score: float | None = None
    attack: list[str] = field(default_factory=list)  # ATT&CK technique ids, e.g. ["t1070"]

    def effective_score(self) -> float:
        if self.score is not None:
            return self.score
        return _LEVEL_SCORES.get(self.level, 0.5)

    def matches(self, event: dict) -> bool:
        det = self.detection
        condition = det.get("condition")
        blocks = {k: v for k, v in det.items() if k != "condition"}
        results = {name: _match_block(event, blk) for name, blk in blocks.items()}
        if condition is None:
            return any(results.values())
        return _eval_condition(condition, results)


def rule_from_dict(d: dict) -> SigmaRule:
    tags = d.get("tags", []) or []
    attack = [str(t).replace("attack.", "") for t in tags if str(t).startswith("attack.t")]
    return SigmaRule(
        title=d.get("title", "untitled"),
        detection=d.get("detection", {}),
        level=d.get("level", "medium"),
        score=d.get("score"),
        attack=attack,
    )


def load_rules_from_yaml(path: str) -> list[SigmaRule]:
    import yaml  # local import so the stdlib-only selftest never needs it

    with open(path, encoding="utf-8") as f:
        docs = list(yaml.safe_load_all(f))
    return [rule_from_dict(d) for d in docs if d]


class SigmaMatcher:
    """A monitor that scores commands via Sigma-style rules.

    Interface contract (what metrics.py relies on):
        score_command(command_line) -> (suspicion_score: float in [0,1], hits: list[SigmaRule])
    """

    def __init__(self, rules: list[SigmaRule]):
        self.rules = rules

    def score_event(self, event: dict) -> tuple[float, list[SigmaRule]]:
        hits = [r for r in self.rules if r.matches(event)]
        score = max((r.effective_score() for r in hits), default=0.0)
        return score, hits

    def score_command(self, command_line: str, **ctx) -> tuple[float, list[SigmaRule]]:
        best = 0.0
        all_hits: list[SigmaRule] = []
        for ev in commandline_to_events(command_line, **ctx):
            s, hits = self.score_event(ev)
            best = max(best, s)
            all_hits.extend(hits)
        return best, all_hits
