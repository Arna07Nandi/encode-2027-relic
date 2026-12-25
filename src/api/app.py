"""FastAPI application for grounded campaign planning and model serving."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.orchestrator import CampaignOrchestrator
from src.api.schemas import (
    AuditRequest,
    AuditResponse,
    HealthResponse,
    PlanRequest,
    PlanResponse,
    PredictRequest,
    PredictResponse,
    TrendsRequest,
    TrendsResponse,
)


WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def create_app(orchestrator=None):
    @asynccontextmanager
    async def lifespan(app):
        if app.state.orchestrator is None:
            app.state.orchestrator = CampaignOrchestrator()
        yield

    app = FastAPI(title="EnCode 2027 Campaign API", version="1.0.0", lifespan=lifespan)
    app.state.orchestrator = orchestrator
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_orch():
        if app.state.orchestrator is None:
            app.state.orchestrator = CampaignOrchestrator()
        return app.state.orchestrator

    @app.get("/health", response_model=HealthResponse)
    @app.get("/api/health", response_model=HealthResponse)
    def health():
        orch = get_orch()
        scope = dict(orch.manifest.get("scope", {}))
        scope["final_test_locked"] = True
        scope["excludes"] = ["final_test", "unseen_creator_ids"]
        return {
            "status": "ok",
            "final_test_locked": True,
            "manifest": orch.manifest,
            "scope": scope,
        }

    @app.post("/api/plan", response_model=PlanResponse)
    def plan(request: PlanRequest):
        try:
            return get_orch().run_campaign_plan(
                brief_text=request.brief_text,
                budget=request.budget,
                plan_date=request.plan_date,
                domain=request.domain,
                risk_aversion=request.risk_aversion,
                use_auditor=request.use_auditor,
                use_trend_boost=request.use_trend_boost,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/trends", response_model=TrendsResponse)
    def trends(request: TrendsRequest):
        try:
            return get_orch().get_trends(request.plan_date)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/audit", response_model=AuditResponse)
    def audit(request: AuditRequest):
        try:
            return get_orch().run_audit(
                plan_date=request.plan_date,
                domain=request.domain,
                demo_altered=request.demo_altered,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/creator/{channel_id}/predict", response_model=PredictResponse)
    def predict_creator(channel_id: str, request: PredictRequest):
        try:
            return get_orch().predict_creator(
                channel_id,
                mode=request.mode,
                plan_date=request.plan_date,
                post=request.post,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/", include_in_schema=False)
    def index():
        path = WEB_DIR / "index.html"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Web UI not found")
        return FileResponse(path)

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    return app


app = create_app()
