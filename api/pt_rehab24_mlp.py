# -*- coding: utf-8 -*-
"""
Inference server — load model once, receive MediaPipe landmarks, return prediction.

Start with:
    uvicorn api.pt_rehab24_mlp:app --reload

POST /predict
    {
      "exercise_id": 1,
      "landmarks": [[x,y,z], ...],   // 33 MediaPipe world landmarks
      // optional session metadata (defaults to training-set modes):
      "cam17_orientation": "front",
      "exercise_subtype":  "standard",
      "lights_on": 1
    }

Response:
    { "correct": true, "probability": 0.83 }
"""

import os
import json
import numpy as np
import pandas as pd
import joblib

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List

from features import (
    ANGLE_CONFIGS, ALL_ANGLE_NAMES, EXERCISE_ANGLE_SET,
    aggregate_angles, ExerciseGroupImputer,
    extract_angles_mediapipe,
)

# ---------------------------------------------------------------------------
# Load artifacts once at startup
# ---------------------------------------------------------------------------

_MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")

def _load(filename):
    path = os.path.join(_MODEL_DIR, filename)
    if not os.path.exists(path):
        raise RuntimeError(
            f"Artifact not found: {path}\n"
            "Run  python scripts/train.py  first to generate model artifacts."
        )
    return path

MODEL       = joblib.load(_load("model.pkl"))
PREPROCESSOR = joblib.load(_load("preprocessor.pkl"))
EX_IMPUTER  = joblib.load(_load("ex_imputer.pkl"))
THRESHOLD   = float(open(_load("threshold.txt")).read())

with open(_load("schema.json")) as f:
    SCHEMA = json.load(f)

NUM_COLS        = SCHEMA["num_cols"]
BIN_COLS        = SCHEMA["bin_cols"]
CAT_COLS        = SCHEMA["cat_cols"]
ANGLE_STAT_COLS = SCHEMA["angle_stat_cols"]
INDICATOR_COLS  = SCHEMA["indicator_cols"]

POS_CLASS_IDX = list(MODEL.classes_).index(1)

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="PT Pose Classifier", version="1.0")


class PredictRequest(BaseModel):
    exercise_id:       int
    landmarks:         List[List[float]] = Field(..., description="33 MediaPipe landmarks [[x,y,z],...]")
    cam17_orientation: Optional[str]     = "front"
    exercise_subtype:  Optional[str]     = "standard"
    lights_on:         Optional[int]     = 1


class PredictResponse(BaseModel):
    correct:     bool
    probability: float


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
    if body.exercise_id not in ANGLE_CONFIGS:
        raise HTTPException(status_code=400, detail=f"exercise_id must be 1–6, got {body.exercise_id}")

    landmarks = np.array(body.landmarks, dtype=np.float32)
    if landmarks.shape != (33, 3):
        raise HTTPException(status_code=400, detail=f"Expected landmarks shape (33, 3), got {landmarks.shape}")

    # ------------------------------------------------------------------
    # 1. Compute angles from the supplied MediaPipe landmarks
    # ------------------------------------------------------------------
    ex_id      = body.exercise_id
    angle_dict = extract_angles_mediapipe(landmarks, ex_id)  # [1-frame batch]
    feats      = aggregate_angles(angle_dict)

    # ------------------------------------------------------------------
    # 2. Add relevance indicators for every angle across all exercises
    # ------------------------------------------------------------------
    relevant = EXERCISE_ANGLE_SET[ex_id]
    for angle_name in ALL_ANGLE_NAMES:
        feats[f"{angle_name}__relevant"] = int(angle_name in relevant)

    # ------------------------------------------------------------------
    # 3. Add metadata columns (all features the model was trained with)
    # ------------------------------------------------------------------
    feats["exercise_id"]       = ex_id
    feats["cam17_orientation"] = body.cam17_orientation
    feats["exercise_subtype"]  = body.exercise_subtype
    feats["lights_on"]         = body.lights_on

    # ------------------------------------------------------------------
    # 4. Build single-row DataFrame with the exact column schema from training.
    #    Angles not measured by this exercise will be absent → NaN → imputed.
    # ------------------------------------------------------------------
    all_cols = NUM_COLS + BIN_COLS + CAT_COLS
    row_df   = pd.DataFrame([feats]).reindex(columns=all_cols)

    # ------------------------------------------------------------------
    # 5. Impute → preprocess → predict
    # ------------------------------------------------------------------
    row_imputed    = EX_IMPUTER.transform(row_df)
    row_processed  = PREPROCESSOR.transform(row_imputed)

    prob    = float(MODEL.predict_proba(row_processed)[0, POS_CLASS_IDX])
    correct = prob >= THRESHOLD

    return PredictResponse(correct=correct, probability=round(prob, 4))


@app.get("/health")
def health():
    return {"status": "ok", "threshold": THRESHOLD}
