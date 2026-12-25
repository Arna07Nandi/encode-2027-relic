"""Pydantic v2 request and response schemas for the EnCode 2027 API."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Model(BaseModel):
    model_config = ConfigDict(extra="allow")


class PlanRequest(_Model):
    brief_text: str = Field(min_length=1)
    budget: float = Field(default=1_000_000, gt=0)
    plan_date: str | None = None
    domain: str | None = None
    risk_aversion: float = Field(default=0.35, ge=0.0, le=1.0)
    use_auditor: bool = True
    use_trend_boost: bool = True

    @field_validator("brief_text")
    @classmethod
    def _strip_brief(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("brief_text must not be empty")
        return value

    @field_validator("budget", mode="before")
    @classmethod
    def _no_bool_budget(cls, value):
        if isinstance(value, bool):
            raise ValueError("budget must be a number")
        return value


class TrendsRequest(_Model):
    plan_date: str | None = None


class AuditRequest(_Model):
    plan_date: str | None = None
    domain: str | None = None
    demo_altered: bool = False


class PredictRequest(_Model):
    mode: Literal["post", "plan"] = "plan"
    plan_date: str | None = None
    post: dict[str, Any] | None = None


class TopTopic(_Model):
    topic: str
    predicted_log_growth: float
    predicted_growth: float
    prev_4w: int
    prev_8w_to_4w: int


class MemoOut(_Model):
    text: str
    grounded: bool
    fallback_used: bool


class BaselineOut(_Model):
    allocations: dict[str, int]
    total_spend: int
    backed_creators: int
    mega_creators: int
    violations: list[Any]
    n_violations: int
    expected_views: float = 0.0
    expected_downside_views: float = 0.0


class AuditorOut(_Model):
    enabled: bool
    n_scored: int
    n_flagged: int
    clean_risk_p90: float
    n_excluded: int
    n_elevated_with_evidence: int


class PlanResponse(_Model):
    plan_date: str
    brief_text: str
    budget: float | int
    domain: str | None = None
    risk_aversion: float
    use_auditor: bool
    use_trend_boost: bool
    total_spend: int
    remaining_budget: float | int
    backed_creators: int
    mega_creators: int
    expected_views: float
    expected_downside_views: float
    expected_lift_pct: float = 0.0
    allocations: dict[str, int]
    violations: list[Any]
    n_violations: int
    n_eligible_creators: int
    n_top_rising_topics: int
    top_rising_topics: list[TopTopic]
    creators: list[dict[str, Any]]
    breakdown: list[dict[str, Any]] = Field(default_factory=list)
    baseline: BaselineOut
    brief_relevance: dict[str, float]
    auditor: AuditorOut
    scope: dict[str, Any]
    final_test_locked: bool
    memo: MemoOut


class TrendsResponse(_Model):
    plan_date: str
    n_eligible_topics: int
    top_topics: list[TopTopic]


class AuditCard(_Model):
    type: str
    probability: float | None = None
    evidence: str


class AuditEvidenceOut(_Model):
    spike: str
    deletion: str
    topic_swap: str
    cards: list[AuditCard]
    summary: str
    head_probabilities: dict[str, float]


class AuditCreatorOut(_Model):
    creator_id: str
    risk_score: float
    flagged: bool
    primary_reason: str
    spike_probability: float
    deletion_probability: float
    topic_swap_probability: float
    signal_scores: dict[str, float]
    altered: bool
    alteration_type: str | None = None
    evidence: AuditEvidenceOut | None = None


class AuditEvidenceCardOut(_Model):
    creator_id: str
    primary_reason: str
    risk_score: float
    summary: str
    cards: list[AuditCard]


class AuditResponse(_Model):
    plan_date: str
    demo_altered: bool
    n_creators: int
    n_flagged: int
    n_altered: int
    clean_risk_p90: float
    creators: list[AuditCreatorOut]
    evidence_cards: list[AuditEvidenceCardOut]
    final_test_locked: bool


class PredictResponse(_Model):
    channel_id: str
    mode: str
    plan_date: str
    median_lift: float
    cqr_80_low: float
    cqr_80_high: float
    median_lift_multiplier: float
    cqr_80_low_multiplier: float
    cqr_80_high_multiplier: float
    usual_result_baseline: float
    n_allowed_priors: int
    volatility_ratio: float
    final_test_locked: bool


class HealthResponse(_Model):
    status: str
    final_test_locked: bool
    manifest: dict[str, Any]
    scope: dict[str, Any]
