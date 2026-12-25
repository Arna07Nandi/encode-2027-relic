import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for _path in (str(REPO_ROOT), str(TESTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from api_fixture_helpers import make_fixture
from src.api.app import create_app
from src.api.orchestrator import CampaignOrchestrator
from src.models.compat import make_logistic_regression
from src.api.grounding import generate_grounded_memo
from src.models.auditor_evidence import build_auditor_evidence


def test_make_logistic_regression_alpha_branch(monkeypatch):
    from src.models import compat

    class FakeAlpha:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    def fake_signature(_obj):
        return SimpleNamespace(parameters={"alpha": None})

    monkeypatch.setattr(compat, "LogisticRegression", FakeAlpha)
    monkeypatch.setattr(compat, "signature", fake_signature)
    model = make_logistic_regression(2.0, max_iter=7, random_state=1)
    assert isinstance(model, FakeAlpha)
    assert model.kwargs["alpha"] == 0.5
    assert "C" not in model.kwargs
    assert model.kwargs["max_iter"] == 7
    assert model.kwargs["random_state"] == 1


def test_make_logistic_regression_c_branch(monkeypatch):
    from src.models import compat

    class FakeC:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    def fake_signature(_obj):
        return SimpleNamespace(parameters={"C": None})

    monkeypatch.setattr(compat, "LogisticRegression", FakeC)
    monkeypatch.setattr(compat, "signature", fake_signature)
    model = make_logistic_regression(2.0, max_iter=7, random_state=1)
    assert isinstance(model, FakeC)
    assert model.kwargs["C"] == 2.0
    assert "alpha" not in model.kwargs


def test_no_datetime_utc_in_src():
    src_dir = REPO_ROOT / "src"
    offenders = []
    for path in src_dir.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "datetime.UTC" in text:
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, offenders


def test_utf8_roundtrip_grounded_memo_and_evidence():
    payload = {
        "plan_date": "2026-08-03T10:16:55Z",
        "brief_text": "Budget gaming headset under 3000 INR 🔥🎧",
        "budget": 1000000,
        "risk_aversion": 0.35,
        "backed_creators": 1,
        "mega_creators": 0,
        "total_spend": 1000000,
        "expected_views": 12345.0,
        "expected_downside_views": 9000.0,
        "n_violations": 0,
        "n_eligible_creators": 1,
        "n_top_rising_topics": 1,
        "top_rising_topics": [],
        "creators": [],
        "baseline": {
            "backed_creators": 1,
            "mega_creators": 0,
            "total_spend": 1000000,
            "expected_views": 10000.0,
            "expected_downside_views": 8000.0,
            "n_violations": 0,
        },
        "auditor": {
            "enabled": True,
            "n_scored": 1,
            "n_flagged": 0,
            "n_excluded": 0,
            "clean_risk_p90": 0.55,
        },
        "scope": {
            "history_cutoff_utc": "2026-08-03T10:16:55Z",
            "tuning_end_utc": "2026-09-28T10:16:55Z",
        },
    }
    memo = generate_grounded_memo(payload)
    assert memo["grounded"] is True
    text = memo["text"]
    roundtrip = text.encode("utf-8").decode("utf-8")
    assert roundtrip == text
    assert "🔥🎧" in payload["brief_text"]

    posts = [
        {
            "video_id": "v1",
            "channel_id": "c1",
            "published_at": "2025-01-01T00:00:00Z",
            "title": "₹10,00,000 deal 🔥🎧",
            "tags": ["deal"],
            "view_count": 1000,
            "like_count": 10,
        }
    ]
    evidence = build_auditor_evidence(posts)
    evidence_text = evidence["summary"]
    assert evidence_text.encode("utf-8").decode("utf-8") == evidence_text


def test_orchestrator_missing_artifacts_raises_actionable_error(tmp_path):
    empty_artifacts = tmp_path / "artifacts"
    empty_artifacts.mkdir()
    with pytest.raises(FileNotFoundError) as exc:
        CampaignOrchestrator(
            artifacts_dir=empty_artifacts, data_dir=tmp_path / "data"
        )
    message = str(exc.value)
    assert "train_artifacts.py" in message


def test_index_loads_when_cwd_is_tmp_path(tmp_path, monkeypatch):
    paths = make_fixture(tmp_path / "fixture")
    orch = CampaignOrchestrator(
        artifacts_dir=paths["artifacts_dir"], data_dir=paths["data_dir"]
    )
    monkeypatch.chdir(tmp_path)
    app = create_app(orch)
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
