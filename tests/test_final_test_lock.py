import hashlib
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FREEZE_DOC = REPO_ROOT / "docs" / "CODE_FREEZE.md"
REPORTS = (
    "final_test_influencer.json",
    "final_test_trend.json",
    "final_test_auditor.json",
    "final_test_spending_plan.json",
    "final_test_summary.json",
)
FROZEN_FILES = {
    "src/models/influencer_intel.py",
    "src/models/cqr.py",
    "src/models/influencer_dropout.py",
    "src/models/trend_scout.py",
    "src/models/trend_vocab.py",
    "src/models/campaign_auditor_core.py",
    "src/models/spending_plan_solver.py",
    "src/models/spending_plan_risk.py",
}
MAX_BYTES = 7000


def _report(name):
    return json.loads((REPO_ROOT / "reports" / name).read_text(encoding="utf-8"))


def test_code_freeze_doc_and_model_hashes_unchanged():
    assert FREEZE_DOC.exists()
    assert FREEZE_DOC.stat().st_size < MAX_BYTES
    text = FREEZE_DOC.read_text(encoding="utf-8")
    assert re.search(
        r"Frozen commit \(`git rev-parse HEAD`\): `[0-9a-f]{40}`", text
    )
    pairs = re.findall(
        r"^- `(src/models/[^`]+)`: `([0-9a-f]{64})`$", text, flags=re.MULTILINE
    )
    assert {name for name, _ in pairs} == FROZEN_FILES
    assert len(pairs) == len(FROZEN_FILES)
    for relative, expected in pairs:
        actual = hashlib.sha256((REPO_ROOT / relative).read_bytes()).hexdigest()
        assert actual == expected, f"{relative} changed after code freeze"


def test_final_test_reports_exist_compact_and_locked():
    report_dir = REPO_ROOT / "reports"
    assert sorted(p.name for p in report_dir.glob("final_test_*.json")) == sorted(REPORTS)
    for name in REPORTS:
        path = report_dir / name
        assert path.exists(), name
        assert path.stat().st_size < MAX_BYTES, (name, path.stat().st_size)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        integrity = data.get("integrity")
        assert isinstance(integrity, dict), name
        assert integrity.get("unseen_creators_in_training") == 0, name
        assert integrity.get("milp_constraint_violations") == 0, name


def test_final_test_leakage_and_milp_invariants():
    influencer = _report("final_test_influencer.json")
    integrity = influencer["integrity"]
    assert integrity["max_train_date_lt_min_final_test_date"] is True
    assert integrity["max_train_date"] < integrity["min_final_test_date"]
    assert integrity["unseen_creators_in_training"] == 0
    assert integrity["refit_on_final_test"] is False
    assert influencer["scope"]["unseen_creators_pool"] == 43
    assert len(influencer["slices"]) == 4

    plan = _report("final_test_spending_plan.json")
    for key in ("clean_all", "clean_gaming"):
        assert plan[key]["per_date"]
        fields = plan[key]["fields"]
        assert fields == ["views", "spend", "violations"]
        viol_idx = fields.index("violations")
        for day in plan[key]["per_date"]:
            for result in day["results"].values():
                assert result[viol_idx] == 0
    stress_fields = plan["stress"]["fields"]
    assert stress_fields == [
        "views", "altered_creators_backed", "altered_spend_wasted", "violations",
    ]
    stress_viol = stress_fields.index("violations")
    for day in plan["stress"]["per_date"]:
        for result in day["results"].values():
            assert result[stress_viol] == 0
    checks = plan["dynamic_budget"]["checks"]
    assert checks == {
        "all_violations_zero": True,
        "all_mega_zero": True,
        "all_max_creator_spend_within_cap": True,
    }
    assert len(plan["dynamic_budget"]["per_date"]) == 5
    for day in plan["dynamic_budget"]["per_date"]:
        assert day["violations"] == 0
        assert day["mega_creators"] == 0
        assert day["max_creator_spend"] <= 210_000
    assert plan["integrity"]["milp_constraint_violations"] == 0

    summary = _report("final_test_summary.json")
    assert summary["integrity"]["unseen_creators_in_training"] == 0
    assert summary["integrity"]["milp_constraint_violations"] == 0
    assert summary["frozen_commit"] in FREEZE_DOC.read_text(encoding="utf-8")
    assert summary["integrity"]["max_train_date_lt_min_final_test_date"] is True
