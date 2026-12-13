from __future__ import annotations

import os
import re
import secrets
import shutil
from pathlib import Path
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader

from churn_analysis import run_analysis


OUTPUT_ROOT = Path(os.environ.get("CHURN_OUTPUT_DIR", "/tmp/churn-output"))
MAX_UPLOAD_BYTES = 4 * 1024 * 1024  # stays under Vercel's request size limit

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Depends(api_key_header)) -> None:
    valid_keys = [
        k.strip() for k in os.environ.get("API_KEYS", "").split(",") if k.strip()
    ]
    if not key or not any(
        secrets.compare_digest(key.encode(), valid.encode()) for valid in valid_keys
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


app = FastAPI(
    title="Customer Churn Analysis API",
    description="Upload a customer CSV to run churn analysis and retrieve its reports.",
    version="1.1.0",
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Customer Churn Analysis API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze", dependencies=[Depends(require_api_key)])
def analyze(file: UploadFile = File(...)) -> dict[str, object]:
    if not file.filename or Path(file.filename).suffix.lower() != ".csv":
        raise HTTPException(status_code=400, detail="Upload a CSV file.")
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CSV must be 4 MB or smaller.")

    run_id = uuid4().hex
    run_directory = OUTPUT_ROOT / run_id
    run_directory.mkdir(parents=True, exist_ok=False)
    input_path = run_directory / "input.csv"

    try:
        with input_path.open("wb") as destination:
            shutil.copyfileobj(file.file, destination)
        results = run_analysis(input_path, run_directory)
    except (ValueError, UnicodeDecodeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        input_path.unlink(missing_ok=True)

    return {
        "run_id": run_id,
        "metrics": results["metrics"],
        "cross_validation": results["cv_results"].round(4).to_dict(orient="index"),
        "confusion_matrix": results["confusion_matrix"].to_dict(orient="index"),
        "top_features": results["feature_importance"].head(20).to_dict(
            orient="records"
        ),
        "artifacts": [
            f"/runs/{run_id}/artifacts/{path.name}"
            for path in sorted(run_directory.iterdir())
            if path.is_file()
        ],
    }


@app.get(
    "/runs/{run_id}/artifacts/{filename}",
    dependencies=[Depends(require_api_key)],
)
def download_artifact(run_id: str, filename: str) -> FileResponse:
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise HTTPException(status_code=404, detail="Analysis run not found.")

    run_directory = OUTPUT_ROOT / run_id
    artifact_path = run_directory / filename
    if (
        not run_directory.is_dir()
        or Path(filename).name != filename
        or not artifact_path.is_file()
    ):
        raise HTTPException(status_code=404, detail="Artifact not found.")

    return FileResponse(artifact_path, filename=filename)