"""Tests for the static Warm Soft Minimalist UI and enriched plan payload."""

import math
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
from src.api.orchestrator import CampaignOrchestrator  # noqa: E402


@pytest.fixture(scope="module")
def web_api(tmp_path_factory):
    paths = make_fixture(tmp_path_factory.mktemp("web_fixture"))
    orch = CampaignOrchestrator(
        artifacts_dir=paths["artifacts_dir"], data_dir=paths["data_dir"]
    )
    return {
        "client": TestClient(create_app(orch)),
        "paths": paths,
        "orch": orch,
    }


def test_index_and_static_assets(web_api):
    resp = web_api["client"].get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    html = resp.text
    assert "/static/styles.css" in html
    assert "/static/app.js" in html
    for asset in (
        "styles.css", "styles_controls.css", "styles_cards.css", "app.js",
        "api_client.js", "render_plan.js", "render_scout_audit.js",
    ):
        asset_resp = web_api["client"].get(f"/static/{asset}")
        assert asset_resp.status_code == 200, asset
        assert asset_resp.content


def test_plan_baseline_expected_views_and_breakdown_titles(web_api):
    resp = web_api["client"].post("/api/plan", json={
        "brief_text": "Budget gaming headset under 3000 INR",
        "budget": 1_000_000,
    })
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["final_test_locked"] is True
    baseline = data["baseline"]
    assert {"expected_views", "expected_downside_views"} <= set(baseline)
    assert baseline["expected_views"] >= 0.0
    assert baseline["expected_downside_views"] >= 0.0
    assert "expected_lift_pct" in data
    assert math.isfinite(float(data["expected_lift_pct"]))
    if baseline["expected_views"] > 0.0:
        expected = (
            (float(data["expected_views"]) - float(baseline["expected_views"]))
            / float(baseline["expected_views"]) * 100.0
        )
        assert float(data["expected_lift_pct"]) == pytest.approx(expected)
    breakdown = data["breakdown"]
    assert breakdown
    required = {
        "creator_id", "title", "domain", "subscriber_band", "price_per_post",
        "posts", "expected_views", "downside_views", "p_delivery",
        "brief_relevance", "risk_score",
    }
    for row in breakdown:
        assert required <= set(row), row.keys()
        assert row["title"]
        assert not str(row["title"]).startswith("UC_FIX")
        assert len(row["p_delivery"]) == 3
    assert any(row["posts"] > 0 and row["title"] for row in breakdown)


def test_prewarmed_date_cache_skips_auditor_features(web_api, monkeypatch):
    paths = web_api["paths"]
    orch = CampaignOrchestrator(
        artifacts_dir=paths["artifacts_dir"], data_dir=paths["data_dir"]
    )
    expected_dates = set(paths["manifest"]["tuning_plan_dates"])
    assert set(orch.date_cache) == expected_dates
    assert all(
        entry.get("trend") and entry.get("auditor")
        for entry in orch.date_cache.values()
    )

    def boom(*args, **kwargs):
        raise AssertionError("auditor raw features must not be recomputed")

    monkeypatch.setattr(orch.auditor, "_raw_features", boom)
    client = TestClient(create_app(orch))
    resp = client.post("/api/plan", json={
        "brief_text": "Budget gaming headset under 3000 INR",
        "budget": 1_000_000,
    })
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["n_violations"] == 0
    assert body["auditor"]["n_scored"] > 0
    trends = client.post("/api/trends", json={})
    assert trends.status_code == 200
    assert trends.json()["top_topics"]
