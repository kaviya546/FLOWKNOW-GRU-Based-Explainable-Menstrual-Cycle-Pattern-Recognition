
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from predict import predict_flowknow, label_encoder, MODEL_PATH, SCALER_PATH, ENCODER_PATH

MODEL_METRICS_PATH = Path(__file__).resolve().parent.parent / "models" / "model_metrics.json"


# ==========================================
# 1. CREATE FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="FlowKnow API",
    description="GRU-based menstrual pattern research demonstration",
    version="1.0.0"
)


# ==========================================
# 2. CORS CONFIGURATION
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==========================================
# 3. INPUT DATA MODEL
# ==========================================

class CycleData(BaseModel):

    cycle_length: float = Field(gt=0)
    period_duration: float = Field(gt=0)

    acne: int = Field(ge=0, le=1)
    fatigue: int = Field(ge=0, le=1)
    mood_changes: int = Field(ge=0, le=1)
    weight_changes: int = Field(ge=0, le=1)
    hair_changes: int = Field(ge=0, le=1)
    cramps: int = Field(ge=0, le=1)

    stress_level: int = Field(ge=0, le=10)


# ==========================================
# 4. HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "FlowKnow API is running successfully!",
        "status": "online"
    }


# ==========================================
# 5. HEALTH CHECK ENDPOINT
# ==========================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "project": "FlowKnow",
        "model": "GRU",
        "model_loaded": MODEL_PATH.is_file(),
        "preprocessing_assets_loaded": SCALER_PATH.is_file() and ENCODER_PATH.is_file(),
    }


# ==========================================
# 6. MODEL PERFORMANCE ENDPOINT
# ==========================================

@app.get("/model-performance")
def model_performance():
    if not MODEL_METRICS_PATH.is_file():
        return {
            "status": "not_evaluated",
            "message": "Model performance metrics are not available yet."
        }

    try:
        with MODEL_METRICS_PATH.open("r", encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)
    except (OSError, json.JSONDecodeError):
        return {
            "status": "unavailable",
            "message": "Model performance metrics could not be loaded."
        }

    return metrics


# ==========================================
# 7. PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
def predict(data: CycleData):

    predicted_class, probabilities = predict_flowknow(
        data.cycle_length,
        data.period_duration,
        data.acne,
        data.fatigue,
        data.mood_changes,
        data.weight_changes,
        data.hair_changes,
        data.cramps,
        data.stress_level
    )

    # Use the actual class names from the trained encoder
    probability_results = {}

    for class_name, probability in zip(
        label_encoder.classes_,
        probabilities
    ):

        probability_results[class_name] = round(
            float(probability) * 100,
            2
        )

    return {
        "predicted_pattern": predicted_class,
        "probabilities": probability_results,
        "disclaimer": (
            "Research demonstration using synthetic data. "
            "This is not a medical diagnosis."
        )
    }
