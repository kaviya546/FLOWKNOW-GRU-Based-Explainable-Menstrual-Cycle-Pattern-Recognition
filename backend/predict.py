"""Inference using the trained FlowKnow GRU and its fitted preprocessing assets."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model


BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
MODEL_PATH = BASE_DIR / "models" / "flowknow_gru_model.keras"
SCALER_PATH = PROCESSED_DIR / "scaler.pkl"
ENCODER_PATH = PROCESSED_DIR / "label_encoder.pkl"

FEATURE_COLUMNS = [
    "cycle_length", "period_duration", "acne", "fatigue", "mood_changes",
    "weight_changes", "hair_changes", "cramps", "stress_level",
]


def load_prediction_assets():
    missing = [
        str(path) for path in (MODEL_PATH, SCALER_PATH, ENCODER_PATH)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Prediction assets are missing: " + ", ".join(missing)
            + ". Run preprocess_data.py and train_gru.py first."
        )

    model = load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(ENCODER_PATH)

    if list(getattr(scaler, "feature_names_in_", FEATURE_COLUMNS)) != FEATURE_COLUMNS:
        raise ValueError("Saved scaler feature order does not match the API feature order.")
    if model.input_shape[-1] != len(FEATURE_COLUMNS):
        raise ValueError("Saved model input dimension does not match the API features.")
    if model.output_shape[-1] != len(label_encoder.classes_):
        raise ValueError("Saved model output dimension does not match the label encoder.")

    return model, scaler, label_encoder


model, scaler, label_encoder = load_prediction_assets()


def predict_flowknow(
    cycle_length,
    period_duration,
    acne,
    fatigue,
    mood_changes,
    weight_changes,
    hair_changes,
    cramps,
    stress_level,
):
    """Return the GRU's most likely pattern and per-class probabilities."""
    values = np.asarray([[
        cycle_length, period_duration, acne, fatigue, mood_changes,
        weight_changes, hair_changes, cramps, stress_level,
    ]], dtype=np.float32)
    scaled = scaler.transform(pd.DataFrame(values, columns=FEATURE_COLUMNS)).astype(np.float32)
    gru_input = scaled.reshape(1, 1, len(FEATURE_COLUMNS))
    probabilities = model.predict(gru_input, verbose=0)[0]
    class_index = int(np.argmax(probabilities))
    return str(label_encoder.classes_[class_index]), probabilities
