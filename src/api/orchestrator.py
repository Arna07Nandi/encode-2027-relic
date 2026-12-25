"""Campaign orchestrator: load seen-only artifacts once, serve fast plans."""

from src.api.orchestrator_audit import AuditMixin
from src.api.orchestrator_base import OrchestratorBase
from src.api.orchestrator_plan import PlanMixin
from src.api.orchestrator_predict import PredictMixin


class CampaignOrchestrator(OrchestratorBase, AuditMixin, PlanMixin, PredictMixin):
    """Seen-only in-memory orchestrator for plans, trends, audits and predictions."""
