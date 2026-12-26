"""Helpers for Agent 3 Campaign Auditor final_test holdout evaluation."""

from src.eval.baselines import auditor_jump_baseline
from src.eval.final_common import rnd

METHODS = ("model_full", "model_views_only", "auditor_jump_baseline")
TYPES = ("spike", "deletion", "topic_swap")
TYPE_OUT_OF = {"spike": 3, "deletion": 3, "topic_swap": 4}
N_DRAWS, SAMPLE_SIZE = 20, 50


def blank():
    return {
        "tp": 0, "fp": 0, "fn": 0, "tn": 0, "hits_per_draw": [],
        "type_hits": {t: 0 for t in TYPES}, "type_total": {t: 0 for t in TYPES},
        "unseen": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
    }


def score_draw(totals, draw, frozen, views_only, unseen_ids):
    posts = draw["posts_by_creator"]
    altered = set(draw["altered_creator_ids"])
    types = {cid: det["type"] for cid, det in draw["alterations"].items()}
    creators = set(posts)
    draw_unseen = creators & unseen_ids
    unseen_alpha = altered & unseen_ids
    flags = {
        "model_full": {
            cid for cid, item in frozen.score_draw(posts).items() if item["flagged"]
        },
        "model_views_only": {
            cid for cid, item in views_only.score_draw(posts).items() if item["flagged"]
        },
        "auditor_jump_baseline": set(
            auditor_jump_baseline(posts)["flagged_creator_ids"]
        ),
    }
    for name, flagged in flags.items():
        acc = totals[name]
        tp = len(flagged & altered)
        fp = len(flagged - altered)
        fn = len(altered - flagged)
        tn = len(creators - flagged - altered)
        acc["tp"] += tp
        acc["fp"] += fp
        acc["fn"] += fn
        acc["tn"] += tn
        acc["hits_per_draw"].append(tp)
        for typ in TYPES:
            ids = {cid for cid in altered if types.get(cid) == typ}
            acc["type_total"][typ] += len(ids)
            acc["type_hits"][typ] += len(flagged & ids)
        u = acc["unseen"]
        u["tp"] += len(flagged & unseen_alpha)
        u["fp"] += len((flagged & draw_unseen) - unseen_alpha)
        u["fn"] += len(unseen_alpha - flagged)
        u["tn"] += len(draw_unseen - flagged - unseen_alpha)
    return draw_unseen, unseen_alpha


def summarize(totals):
    n_instances = N_DRAWS * SAMPLE_SIZE
    methods = {}
    for name in METHODS:
        acc = totals[name]
        tp, fp, fn, tn = acc["tp"], acc["fp"], acc["fn"], acc["tn"]
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        by_type = {}
        for typ in TYPES:
            hits, total = acc["type_hits"][typ], acc["type_total"][typ]
            by_type[typ] = {
                "mean_hits_per_draw": rnd(hits / N_DRAWS, 3),
                "out_of": TYPE_OUT_OF[typ],
                "recall": rnd(hits / total if total else 0.0),
                "hits_total": hits, "total": total,
            }
        u = acc["unseen"]
        u_total = u["tp"] + u["fp"] + u["fn"] + u["tn"]
        u_recall = u["tp"] / (u["tp"] + u["fn"]) if (u["tp"] + u["fn"]) else 0.0
        methods[name] = {
            "mean_hits_per_10": rnd(sum(acc["hits_per_draw"]) / N_DRAWS, 3),
            "precision": rnd(precision), "recall": rnd(recall), "f1": rnd(f1),
            "accuracy": rnd((tp + tn) / n_instances),
            "recall_by_type": by_type,
            "unseen": {
                "instances": u_total,
                "accuracy": rnd((u["tp"] + u["tn"]) / u_total) if u_total else None,
                "recall": rnd(u_recall),
                "tp": u["tp"], "fp": u["fp"], "fn": u["fn"], "tn": u["tn"],
            },
        }
    return methods
