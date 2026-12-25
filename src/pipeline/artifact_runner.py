"""Parallel or sequential training jobs for seen-only offline artifacts."""

import json
import multiprocessing
import os
from pathlib import Path

from src.eval.baselines import generate_auditor_draws
from src.models.trend_scout import TrendScoutModel
from src.pipeline.artifact_fit import fit_influencer_pair
from src.pipeline.artifact_store import (
    CAMPAIGN_AUDITOR,
    INFLUENCER_PLAN,
    INFLUENCER_POST,
    TREND_SCOUT,
    save_joblib,
    wrap_influencer,
)
from src.pipeline.auditor_fit import fit_auditor

_STATE = {}


def _run_influencer(state):
    use_dropout = False
    report_path = Path("reports") / "tuning_influencer_v3.json"
    if not report_path.exists():
        report_path = Path(state.get("repo_root", ".")) / report_path
    try:
        with open(report_path, "r", encoding="utf-8") as handle:
            report = json.load(handle)
        cold_mae = float(report["models"]["unseen_5fold_3post_coldstart_dropout"]["mae"])
        post_drop_mae = float(report["models"]["post_full_history_dropout"]["mae"])
        post_drop_cov = float(report["models"]["post_full_history_dropout"]["coverage"])
        cold_cov = float(report["models"]["unseen_5fold_3post_coldstart_dropout"]["coverage"])
        v2_post_mae = 0.944470994194796
        if (cold_mae < 0.9997 and post_drop_mae <= v2_post_mae + 0.005
                and 0.75 <= post_drop_cov <= 0.85 and 0.75 <= cold_cov <= 0.85):
            use_dropout = True
    except Exception:
        use_dropout = False
    post, post_meta, plan, plan_meta = fit_influencer_pair(
        state["fit_train"], state["cqr_cal"], state["history_index"],
        state["text_vectorizer"], seed=state["seed"],
        use_history_dropout=use_dropout,
    )
    save_joblib(
        state["artifacts_dir"] / INFLUENCER_POST,
        wrap_influencer(post, state["text_vectorizer"]),
    )
    save_joblib(
        state["artifacts_dir"] / INFLUENCER_PLAN,
        wrap_influencer(plan, state["text_vectorizer"]),
    )
    return {"post_meta": post_meta, "plan_meta": plan_meta}


def _run_auditor_trend(state):
    trend = TrendScoutModel(
        top_k=state["top_k"], min_creators=state["min_creators"]
    ).fit(state["train_posts"], state["train_end"])
    save_joblib(state["artifacts_dir"] / TREND_SCOUT, trend)
    train_by = state["train_by"]
    draws = generate_auditor_draws(
        train_by, state["domains"], n_draws=state["n_train_draws"],
        sample_size=min(50, len(train_by)), seed=state["train_draw_seed"],
    )
    auditor = fit_auditor(draws)
    save_joblib(state["artifacts_dir"] / CAMPAIGN_AUDITOR, auditor)
    return {
        "trend_info": {
            "topics": list(trend.topics_),
            "n_topics": len(trend.topics_),
            "n_train_snapshots": len(trend.snapshot_dates_),
        },
        "auditor_info": {
            "train_draws": int(len(draws)),
            "train_seed": state["train_draw_seed"],
            "clean_risk_p90": float(auditor.clean_risk_p90),
        },
    }


def _queue_worker(job, queue):
    try:
        queue.put(("ok", job(_STATE)))
    except Exception as exc:
        queue.put(("error", repr(exc)))


def run_training_jobs(state, use_parallel=True):
    workers = os.cpu_count() or 1
    can_fork = "fork" in multiprocessing.get_all_start_methods()
    sequential = (
        os.environ.get("ENCORE_SEQUENTIAL") == "1"
        or not use_parallel or workers < 2 or not can_fork
    )
    if sequential:
        infl = _run_influencer(state)
        other = _run_auditor_trend(state)
        return {**infl, **other}
    global _STATE
    _STATE = state
    ctx = multiprocessing.get_context("fork")
    queues = [ctx.Queue(), ctx.Queue()]
    procs = [
        ctx.Process(target=_queue_worker, args=(_run_influencer, queues[0])),
        ctx.Process(target=_queue_worker, args=(_run_auditor_trend, queues[1])),
    ]
    for proc in procs:
        proc.start()
    results = [queue.get(timeout=240) for queue in queues]
    for proc in procs:
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"Artifact worker failed with exit code {proc.exitcode}")
    merged = {}
    for status, payload in results:
        if status != "ok":
            raise RuntimeError(f"Artifact worker failed: {payload}")
        merged.update(payload)
    return merged
