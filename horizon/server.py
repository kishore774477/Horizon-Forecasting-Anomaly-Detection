from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .anomaly import cusum, rolling_zscore
from .backtest import error_summary, walk_forward_backtest
from .decomposition import decompose
from .evaluate import (
    anomaly_demo, ar_parameter_recovery_demo, decomposition_demo,
    forecaster_comparison_demo, leakage_demo,
)
from .forecasters import FORECASTER_REGISTRY

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"


class DecomposeRequest(BaseModel):
    series: List[float]
    period: int


class AnomalyRequest(BaseModel):
    residuals: List[float]
    window: int = 10
    zscore_threshold: float = 3.0


def create_app() -> FastAPI:
    app = FastAPI(title="Horizon")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/meta")
    def meta():
        return {"name": "Horizon", "forecasters": list(FORECASTER_REGISTRY.keys())}

    @app.get("/api/decomposition/demo")
    def decomposition_demo_endpoint():
        return decomposition_demo()

    @app.post("/api/decomposition")
    def decompose_endpoint(req: DecomposeRequest):
        if len(req.series) < 2 * req.period:
            raise HTTPException(400, "series must be at least two full periods long")
        return decompose(req.series, req.period)

    @app.get("/api/ar-recovery/demo")
    def ar_recovery_demo_endpoint():
        return ar_parameter_recovery_demo()

    @app.get("/api/forecasters/demo")
    def forecasters_demo_endpoint():
        return forecaster_comparison_demo()

    @app.get("/api/leakage/demo")
    def leakage_demo_endpoint():
        return leakage_demo()

    @app.get("/api/anomaly/demo")
    def anomaly_demo_endpoint():
        return anomaly_demo()

    @app.post("/api/anomaly/detect")
    def anomaly_detect(req: AnomalyRequest):
        if len(req.residuals) < 5:
            raise HTTPException(400, "need at least 5 residuals")
        z = rolling_zscore(req.residuals, req.window, req.zscore_threshold)
        c = cusum(req.residuals)
        return {"zscore": z, "cusum": c}

    if WEB_DIR.exists():
        app.mount("/web", StaticFiles(directory=str(WEB_DIR)), name="web")

        @app.get("/")
        def index():
            return RedirectResponse(url="/web/index.html")

    return app


app = create_app()
