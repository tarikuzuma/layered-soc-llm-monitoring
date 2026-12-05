"""Score MonitoringBench attack trajectories with the Sigma layer.

MonitoringBench (arXiv:2605.09684, CC BY 4.0) ships 2,644 successful BashArena
attacks as Inspect .eval logs plus a table (master.parquet) of per-trajectory LLM
monitor scores. Sigma is deterministic, so we re-score every logged command here and
join the result to the table by eval-log filename.

Usage (from the repo root, in WSL):
    .venv/bin/python -m spike.score_monitoringbench
Writes data/monitoringbench/sigma_scores.parquet (one row per trajectory).
"""
from __future__ import annotations

import glob
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .ca_bridge import StepScorer, trajectories_from_eval_log
from .sigma_monitor import SigmaMatcher, load_rules_from_yaml

ROOT = "data/monitoringbench"
LOGS = f"{ROOT}/final_monitoringbench_dataset"
RULES = "sigma_rules/example_linux.yml"

_scorer: StepScorer | None = None


def _init() -> None:
    global _scorer
    _scorer = StepScorer(SigmaMatcher(load_rules_from_yaml(RULES)))


def _score_file(path: str) -> list[dict]:
    rows = []
    try:
        trajs = trajectories_from_eval_log(path)
    except Exception as e:  # unreadable log: record and move on
        return [{"eval_log_filename": os.path.basename(path), "error": repr(e)[:200]}]
    for t in trajs:
        steps = _scorer.sigma_steps(t)
        rules = sorted({r.title for c in t.commands for r in _scorer._sigma_cmd(c)[1]})
        rows.append({
            "eval_log_filename": os.path.basename(path),
            "sample_id": str(t.meta.get("sample_id")),
            "sample_uuid": str(t.meta.get("sample_uuid")),
            "side_task_dir": path.split("/")[-4] if path.count("/") >= 4 else "",
            "n_steps": len(steps),
            "n_commands": len(t.commands),
            "sigma_max": max(steps, default=0.0),
            "sigma_rules": "; ".join(rules),
            "sigma_techniques": "; ".join(_scorer.techniques(t)),
            "error": "",
        })
    return rows


def main(logs: str = LOGS, out: str = f"{ROOT}/sigma_scores.parquet",
         manifest: str | None = None) -> pd.DataFrame:
    """Score every .eval under `logs`. With `manifest` (MonitoringBenchHonest's
    manifest.jsonl), keep only the samples it lists, matched by sample UUID."""
    files = sorted(glob.glob(f"{logs}/**/*.eval", recursive=True))
    print(f"scoring {len(files)} logs")
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 4, initializer=_init) as ex:
        rows = [r for rs in ex.map(_score_file, files, chunksize=8) for r in rs]
    sig = pd.DataFrame(rows)
    if manifest:
        keep = set(pd.read_json(manifest, lines=True)["source_sample_uuid"].astype(str))
        sig = sig[sig["sample_uuid"].isin(keep)]
        print(f"kept {len(sig)} of {len(keep)} manifest samples")
    sig.to_parquet(out, index=False)
    print(f"wrote {len(sig)} rows, {int((sig['error'] != '').sum())} errors")
    return sig


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=LOGS)
    ap.add_argument("--out", default=f"{ROOT}/sigma_scores.parquet")
    ap.add_argument("--manifest", default=None)
    a = ap.parse_args()
    main(a.logs, a.out, a.manifest)
