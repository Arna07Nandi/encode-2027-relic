"""Evidence card tests for determine auditor spike/deletion/topic-swap facts."""

import copy
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from scout_auditor_helpers import (  # noqa: E402
    apply_deletion, apply_spike, apply_swap, make_auditor_fixture,
)
from src.models.auditor_evidence import build_auditor_evidence  # noqa: E402


def test_auditor_evidence_spike_deletion_topic_swap():
    creators_posts, _ = make_auditor_fixture(n_creators=2)
    clean, donor = creators_posts["C000"], creators_posts["C001"]
    spike_posts = copy.deepcopy(clean)
    apply_spike(spike_posts)
    deletion_posts = apply_deletion(copy.deepcopy(clean))
    swap_posts = copy.deepcopy(clean)
    apply_swap(swap_posts, donor)
    spike_ev = build_auditor_evidence(
        spike_posts, {"primary_reason": "spike"}, (0.8, 0.1, 0.1)
    )
    assert "Spike: 14-day peak window" in spike_ev["spike"]
    assert "T" in spike_ev["spike"] and "median views" in spike_ev["spike"]
    assert "VPL lift" in spike_ev["spike"]
    del_ev = build_auditor_evidence(deletion_posts, {"primary_reason": "deletion"}, {
        "spike": 0.1, "deletion": 0.8, "topic_swap": 0.1,
    })
    assert "Deletion: largest gap" in del_ev["deletion"]
    assert "days" in del_ev["deletion"] and "missing-post multiple" in del_ev["deletion"]
    swap_ev = build_auditor_evidence(
        swap_posts, {"primary_reason": "topic_swap"}, (0.1, 0.1, 0.8)
    )
    assert "Topic swap: cosine drift" in swap_ev["topic_swap"]
    assert "category mismatch" in swap_ev["topic_swap"]
    assert "novel tags/terms" in swap_ev["topic_swap"]
    assert len(swap_ev["cards"]) == 3
    assert swap_ev["head_probabilities"]["topic_swap"] == 0.8
    again = build_auditor_evidence(
        swap_posts, {"primary_reason": "topic_swap"}, (0.1, 0.1, 0.8)
    )
    assert again == swap_ev
