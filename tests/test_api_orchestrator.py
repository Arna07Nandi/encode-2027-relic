"""API, orchestrator and grounding tests on lightweight fixture artifacts."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for _path in (str(REPO_ROOT), str(TESTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from api_fixture_helpers import make_fixture  # noqa: E402
from src.api.app import create_app  # noqa: E402
from src.api.grounding import (  # noqa: E402
    collect_allowed_numbers, generate_grounded_memo, verify_grounded_numbers,
)
from src.api.orchestrator import CampaignOrchestrator  # noqa: E402
from src.api.schemas import (  # noqa: E402
    AuditResponse, HealthResponse, PlanResponse, PredictResponse, TrendsResponse,
)


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    paths = make_fixture(tmp_path_factory.mktemp("api_fixture"))
    orch = CampaignOrchestrator(
        artifacts_dir=paths["artifacts_dir"], data_dir=paths["data_dir"]
    )
    client = TestClient(create_app(orch))
    return {"client": client, "paths": paths}


def test_health_and_scope(api):
    resp = api["client"].get("/health")
    assert resp.status_code == 200
    body = HealthResponse.model_validate(resp.json())
    assert body.status == "ok"
    assert body.final_test_locked is True
    assert body.scope["final_test_posts_loaded"] == 0
    assert body.scope["unseen_posts_loaded"] == 0
    assert body.manifest["topics"]
    assert len(body.manifest["tuning_plan_dates"]) == 5


def test_plan_budget_and_dynamic(api):
    for budget in (1_000_000, 600_000):
        resp = api["client"].post("/api/plan", json={
            "brief_text": "Budget gaming headset under 3000 INR", "budget": budget,
        })
        assert resp.status_code == 200, resp.text
        body = PlanResponse.model_validate(resp.json())
        assert body.budget == budget
        assert body.n_violations == 0
        assert body.violations == []
        assert body.backed_creators >= 4
        assert body.total_spend <= budget
        assert body.memo.grounded is True
        assert len(body.top_rising_topics) == 10
        assert body.n_top_rising_topics == 10
        creator = body.creators[0]
        assert {"cqr_80_low", "cqr_80_high", "delivery_probabilities",
                "risk_score", "auditor_evidence"} <= set(creator)
        assert len(creator["delivery_probabilities"]) == 3
        assert body.baseline.backed_creators >= 0
        if budget == 600_000:
            assert body.mega_creators == 0


def test_trends_endpoint(api):
    resp = api["client"].post("/api/trends", json={})
    assert resp.status_code == 200
    body = TrendsResponse.model_validate(resp.json())
    assert len(body.top_topics) == 10
    assert body.plan_date == api["paths"]["manifest"]["tuning_plan_dates"][-1]
    growth = [item.predicted_log_growth for item in body.top_topics]
    assert growth == sorted(growth, reverse=True)


def test_audit_endpoint_clean_and_demo(api):
    clean = api["client"].post("/api/audit", json={})
    assert clean.status_code == 200, clean.text
    body = AuditResponse.model_validate(clean.json())
    assert body.n_creators == 24
    assert body.n_flagged >= 1
    assert body.evidence_cards
    first = body.creators[0]
    assert first.primary_reason in {"clean", "spike", "deletion", "topic_swap"}
    card = body.evidence_cards[0]
    assert len(card.cards) == 3
    assert all(item.evidence for item in card.cards)
    demo = api["client"].post("/api/audit", json={"demo_altered": True})
    assert demo.status_code == 200, demo.text
    demo_body = AuditResponse.model_validate(demo.json())
    assert demo_body.demo_altered is True
    assert demo_body.n_altered == 10
    assert any(row.altered for row in demo_body.creators)
    assert any(row.alteration_type in {"spike", "deletion", "topic_swap"}
               for row in demo_body.creators)


def test_predict_endpoint_plan_and_post(api):
    cid = api["paths"]["first_seen"]
    plan = api["client"].post(f"/api/creator/{cid}/predict", json={"mode": "plan"})
    assert plan.status_code == 200, plan.text
    body = PredictResponse.model_validate(plan.json())
    assert body.mode == "plan"
    assert body.cqr_80_low <= body.cqr_80_high
    assert body.usual_result_baseline > 0.0
    assert body.median_lift_multiplier > 0.0
    post = api["client"].post(f"/api/creator/{cid}/predict", json={
        "mode": "post",
        "post": {"title": "gaming headset review", "tags": ["gaming", "headset"],
                 "description": "review", "duration": "PT10M", "category_id": "20"},
    })
    assert post.status_code == 200, post.text
    post_body = PredictResponse.model_validate(post.json())
    assert post_body.mode == "post"
    assert post_body.cqr_80_low <= post_body.cqr_80_high
    missing = api["client"].post("/api/creator/NOPE/predict", json={"mode": "plan"})
    assert missing.status_code == 404


def test_verify_grounded_numbers_and_memo_fallback(api):
    payload = {"total_spend": 240000, "backed_creators": 6, "budget": 1000000}
    allowed = collect_allowed_numbers(payload)
    assert verify_grounded_numbers(
        "Spend 240000 across 6 creators with budget 1000000.", allowed
    ) is True
    assert verify_grounded_numbers("Spend 999999 across 6 creators.", allowed) is False
    resp = api["client"].post("/api/plan", json={
        "brief_text": "Budget gaming headset under 3000 INR", "budget": 1_000_000,
    })
    plan_body = resp.json()
    polished = generate_grounded_memo(
        plan_body, polish_hook=lambda memo, _p: memo + " Hallucinated 9999999."
    )
    assert polished["fallback_used"] is True
    assert polished["grounded"] is True
    assert "9999999" not in polished["text"]
