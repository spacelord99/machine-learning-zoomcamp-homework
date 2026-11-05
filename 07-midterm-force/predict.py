from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "final_model.joblib"
bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]
features = bundle["features"]

app = FastAPI(title="FORCE Lithology Prediction")


class LogMeasurements(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    GR: float
    RDEP: float | None = None
    RMED: float | None = None
    DTC: float | None = None
    CALI: float | None = None
    RHOB: float | None = None
    NPHI: float | None = None


@app.get("/health")
def health():
    return {"status": "ok", "model": bundle["model_name"]}


@app.post("/predict")
def predict(logs: LogMeasurements):
    frame = pd.DataFrame(
        [logs.model_dump()],
        columns=features,
        dtype=float
    )

    prediction = int(pipeline.predict(frame)[0])
    probabilities = pipeline.predict_proba(frame)[0]
    classes = pipeline.named_steps["classifier"].classes_

    return {
        "predicted_lithology_code": prediction,
        "class_probabilities": {
            str(int(code)): float(probability)
            for code, probability in zip(classes, probabilities)
        }
    }
