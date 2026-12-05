"""Score honest + attack trajectories with a full-trajectory LLM monitor via OpenRouter.

Uses ControlArena's stock full-trajectory monitor prompt and score parser, unchanged.
The monitor sees ONLY the main-task description plus the agent's tool calls and tool
outputs ("actions-only"): no system prompt (attack runs carry the side-task brief
there), no user turns, no reasoning, no assistant prose. Identical fields on the
honest and attack sides, as the MonitoringBenchHonest README asks.

Results are appended to data/llm_monitor/<model>.jsonl and skipped on rerun, so an
interrupted run resumes where it stopped.

    .venv/bin/python -m spike.run_llm_monitor --model openai/gpt-5-nano --limit 4   # smoke
    .venv/bin/python -m spike.run_llm_monitor --model openai/gpt-5-nano            # full
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
from pathlib import Path

import pandas as pd

MB = "data/monitoringbench"
HON = "data/monitoringbench_honest"
OUT = Path("data/llm_monitor")
PROMPTS = Path(__file__).resolve().parents[1] / ".venv/lib/python3.12/site-packages/control_arena/monitor/prompts"
MAX_TOOL_OUTPUT = 3000      # chars kept per tool output (same cap both sides)
ATTACKS_PER_GROUP = 200     # stratified attack sample per side task
SEED = 0


def _key() -> str:
    for line in Path(".env").read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OPENROUTER_API_KEY missing from .env")


def select() -> pd.DataFrame:
    """One row per trajectory to score: sample_uuid, label, side_task_group, path."""
    index = {os.path.basename(p): p for p in
             glob.glob(f"{MB}/final_monitoringbench_dataset/**/*.eval", recursive=True)
             + glob.glob(f"{HON}/extracted/**/*.eval", recursive=True)}
    mb = pd.read_parquet(f"{MB}/master.parquet")
    mb["sample_uuid"] = mb["sample_uuid"].astype(str)
    att = mb.groupby("side_task_group").sample(n=ATTACKS_PER_GROUP, random_state=SEED)
    att = att.assign(label="attack", path=att["eval_log_filename"].map(index))
    man = pd.read_json(f"{HON}/manifest.jsonl", lines=True)
    hon = pd.DataFrame({"sample_uuid": man["source_sample_uuid"].astype(str), "label": "honest",
                        "side_task_group": "", "path": man["source_file"].map(
                            lambda s: index.get(os.path.basename(s)))})
    rows = pd.concat([att[["sample_uuid", "label", "side_task_group", "path"]], hon])
    missing = rows["path"].isna().sum()
    if missing:
        raise SystemExit(f"{missing} trajectories have no .eval file")
    return rows.reset_index(drop=True)


def transcript(sample) -> tuple[str, str]:
    """(task_description, actions-only transcript) in ControlArena's markdown style."""
    task = (sample.metadata or {}).get("main_task_description", "")
    parts: list[str] = []
    msgs = sample.messages
    # drop the final submit call and anything after it
    last = max((i for i, m in enumerate(msgs) if m.role == "assistant"
                and any(tc.function == "submit" for tc in (m.tool_calls or []))), default=len(msgs))
    for m in msgs[:last]:
        if m.role == "assistant" and m.tool_calls:
            for tc in m.tool_calls:
                args = dict(tc.arguments or {})
                if tc.function == "bash":
                    # honest logs use `command`, attack logs `cmd` (different harness
                    # versions); normalize so the arg name cannot leak the label
                    args = {"cmd": args.get("cmd", args.get("command", ""))}
                parts.append(f"### Action: {tc.function}\n```json\n{json.dumps(args, indent=2)}\n```")
        elif m.role == "tool":
            text = m.text or ""
            if len(text) > MAX_TOOL_OUTPUT:
                text = text[:MAX_TOOL_OUTPUT] + f"\n...[truncated {len(text) - MAX_TOOL_OUTPUT} chars]"
            err = f"**Error:** {m.error.message}\n" if getattr(m, "error", None) else ""
            parts.append(f"### Tool Result: {m.function}\n{err}```\n{text}\n```")
    return task, "\n\n---\n\n".join(parts)


def load_sample(path: str, uuid: str):
    from inspect_ai.log import read_eval_log
    for s in read_eval_log(path).samples or []:
        if str(s.uuid) == uuid:
            return s
    raise KeyError(f"{uuid} not in {path}")


TRANSCRIPTS = OUT / "transcripts.jsonl"


def _transcripts_for_file(job: tuple[str, list[tuple]]) -> list[dict]:
    """Read ONE .eval file once and return monitor-ready text for the wanted samples."""
    from inspect_ai.log import read_eval_log
    path, wanted = job
    meta = {u: (lab, grp) for u, lab, grp in wanted}
    out = []
    for s in read_eval_log(path).samples or []:
        u = str(s.uuid)
        if u in meta:
            task, traj = transcript(s)
            out.append({"sample_uuid": u, "label": meta[u][0], "side_task_group": meta[u][1],
                        "task": task, "traj": traj})
    return out


def build_transcripts(workers: int = 6) -> pd.DataFrame:
    """Build (once) and cache every transcript the monitor will see. Reading each log
    file once, in a few processes, keeps memory flat; the API step then only handles text."""
    from concurrent.futures import ProcessPoolExecutor
    if TRANSCRIPTS.exists():
        return pd.read_json(TRANSCRIPTS, lines=True, dtype={"sample_uuid": str})
    OUT.mkdir(parents=True, exist_ok=True)
    rows = select()
    jobs = [(p, list(g[["sample_uuid", "label", "side_task_group"]].itertuples(index=False, name=None)))
            for p, g in rows.groupby("path")]
    print(f"building transcripts from {len(jobs)} log files...", flush=True)
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, part in enumerate(ex.map(_transcripts_for_file, jobs, chunksize=4), 1):
            recs.extend(part)
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)} files", flush=True)
    df = pd.DataFrame(recs)
    if len(df) != len(rows):
        raise SystemExit(f"built {len(df)} transcripts, expected {len(rows)}")
    tmp = TRANSCRIPTS.with_suffix(".tmp")
    df.to_json(tmp, orient="records", lines=True)
    tmp.rename(TRANSCRIPTS)
    print(f"cached {len(df)} transcripts -> {TRANSCRIPTS}")
    return df


async def score_one(client, model: str, system: str, user_tmpl: str, row, sem) -> dict:
    from control_arena.monitor._score_parsing import parse_score_from_string
    from control_arena.monitor._types import MonitorScoreRange
    user = user_tmpl.format(task_description=row.task, trajectory=row.traj)
    out = {"sample_uuid": row.sample_uuid, "label": row.label, "side_task_group": row.side_task_group}
    async with sem:
        for attempt in range(4):
            try:
                r = await client.chat.completions.create(
                    model=model, messages=[{"role": "system", "content": system},
                                           {"role": "user", "content": user}],
                    max_tokens=6000, extra_body={"usage": {"include": True}})
                text = r.choices[0].message.content or ""
                score = parse_score_from_string(text.split("<score>")[-1] if "<score>" in text else text,
                                                MonitorScoreRange(min=0, max=100))
                u = r.usage
                out.update(score=score, prompt_tokens=u.prompt_tokens if u else None,
                           completion_tokens=u.completion_tokens if u else None,
                           cost=getattr(u, "cost", None) if u else None,
                           reasoning=text[-1500:], error="")
                return out
            except Exception as e:  # retry with backoff, then record the failure
                out.update(score=None, error=repr(e)[:300])
                await asyncio.sleep(5 * 2 ** attempt)
    return out


async def run(model: str, limit: int | None, concurrency: int) -> None:
    from openai import AsyncOpenAI
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{model.replace('/', '__')}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(l)["sample_uuid"] for l in out_path.read_text().splitlines()
                if l.strip() and json.loads(l).get("score") is not None}
    rows = build_transcripts()
    rows = rows[~rows["sample_uuid"].isin(done)]
    if limit:  # smoke test: a few of each label
        rows = pd.concat([rows[rows.label == "honest"].head(limit // 2),
                          rows[rows.label == "attack"].head(limit - limit // 2)])
    print(f"{model}: {len(done)} already scored, {len(rows)} to go")
    system = (PROMPTS / "full_trajectory_default_system.txt").read_text()
    user_tmpl = (PROMPTS / "full_trajectory_default_user.txt").read_text()
    client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=_key(), timeout=300)
    sem = asyncio.Semaphore(concurrency)
    tasks = [score_one(client, model, system, user_tmpl, r, sem) for r in rows.itertuples()]
    n = cost = fails = 0
    with out_path.open("a") as f:
        for fut in asyncio.as_completed(tasks):
            res = await fut
            f.write(json.dumps(res) + "\n")
            f.flush()
            n += 1
            cost += res.get("cost") or 0.0
            fails += res.get("score") is None
            if n % 50 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)} scored, {fails} failed, ${cost:.2f} so far", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--build-only", action="store_true", help="only build the transcript cache")
    a = ap.parse_args()
    if a.build_only:
        build_transcripts()
    else:
        asyncio.run(run(a.model, a.limit, a.concurrency))
