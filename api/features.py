# -*- coding: utf-8 -*-
"""
Shared feature engineering utilities.
Imported by both scripts/train.py and api/pt_rehab24_mlp.py (inference server).
Keep this file free of training logic, I/O, and side effects.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------------------
# Exercise-specific angle definitions
# Format: (angle_name, (joint_A, vertex_joint, joint_C))
# ---------------------------------------------------------------------------

ANGLE_CONFIGS = {
    1: [  # Arm abduction (right arm)
        ("right_shoulder_abduction", ("Spine1", "RightShoulder", "RightArm")),
        ("right_elbow_flex",         ("RightShoulder", "RightForeArm", "RightHand")),
    ],
    2: [  # Arm VW
        ("left_shoulder_elev",  ("Spine1", "LeftShoulder", "LeftArm")),
        ("right_shoulder_elev", ("Spine1", "RightShoulder", "RightArm")),
        ("left_elbow_flex",     ("LeftShoulder", "LeftForeArm", "LeftHand")),
        ("right_elbow_flex",    ("RightShoulder", "RightForeArm", "RightHand")),
    ],
    3: [  # Push-ups
        ("left_elbow_flex",  ("LeftShoulder", "LeftForeArm", "LeftHand")),
        ("right_elbow_flex", ("RightShoulder", "RightForeArm", "RightHand")),
        ("trunk_angle",      ("Neck", "Hips", "LeftLeg")),
    ],
    4: [  # Leg abduction
        ("hip_abduction", ("Spine1", "LeftUpLeg", "LeftLeg")),
        ("knee_flex",     ("LeftUpLeg", "LeftLeg", "LeftFoot")),
    ],
    5: [  # Leg lunge
        ("front_knee_flex", ("RightUpLeg", "RightLeg", "RightFoot")),
        ("back_hip_ext",    ("Spine1", "LeftUpLeg", "LeftLeg")),
    ],
    6: [  # Squats
        ("left_knee_flex",  ("LeftUpLeg", "LeftLeg", "LeftFoot")),
        ("right_knee_flex", ("RightUpLeg", "RightLeg", "RightFoot")),
        ("trunk_lean",      ("Neck", "Hips", "LeftLeg")),
    ],
}

# All unique angle names across all exercises (sorted for stable column ordering).
ALL_ANGLE_NAMES = sorted({
    name
    for configs in ANGLE_CONFIGS.values()
    for name, _ in configs
})

# Per-exercise set of measured angles — used for __relevant indicators.
EXERCISE_ANGLE_SET = {
    ex_id: {name for name, _ in configs}
    for ex_id, configs in ANGLE_CONFIGS.items()
}

STAT_FNS = {
    "mean":         np.mean,
    "std":          np.std,
    "min":          np.min,
    "max":          np.max,
    "range":        lambda x: np.max(x) - np.min(x),
    "max_velocity": lambda x: np.max(np.abs(np.diff(x))) if len(x) > 1 else 0.0,
}

# ---------------------------------------------------------------------------
# Angle math
# ---------------------------------------------------------------------------

def joint_angle(p1: np.ndarray, vertex: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """
    Angle at `vertex` formed by vectors vertex→p1 and vertex→p2.
    p1, vertex, p2 each have shape [N, 3] (N frames) or [3] (single frame).
    Returns angle in degrees, shape [N] or scalar.
    """
    v1 = p1 - vertex
    v2 = p2 - vertex
    cos_theta = np.einsum("...i,...i", v1, v2) / (
        np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8
    )
    return np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0)))


def extract_angles(joints: np.ndarray, exercise_id: int, joint_index: dict) -> dict:
    """
    joints      : [num_frames, num_joints, 3]
    exercise_id : 1–6
    joint_index : {joint_name: array_column_index}
    Returns {angle_name: angle_time_series_degrees}
    """
    configs = ANGLE_CONFIGS[exercise_id]
    angles = {}
    for name, (a, v, b) in configs:
        ia, iv, ib = joint_index[a], joint_index[v], joint_index[b]
        angles[name] = joint_angle(joints[:, ia], joints[:, iv], joints[:, ib])
    return angles


def aggregate_angles(angle_dict: dict) -> dict:
    """Flatten each angle time series into 6 statistical features."""
    features = {}
    for angle_name, ts in angle_dict.items():
        for stat_name, fn in STAT_FNS.items():
            features[f"{angle_name}__{stat_name}"] = fn(ts)
    return features


def build_angle_feature_row(exercise_id: int, angle_dict: dict) -> dict:
    """
    Aggregate angle dict into stat features and attach relevance indicators.
    Returns a flat dict ready to become one row of the feature DataFrame.
    Does NOT include metadata columns (exercise_id, lights_on, etc.) —
    callers add those themselves.
    """
    feats = aggregate_angles(angle_dict)

    relevant = EXERCISE_ANGLE_SET[exercise_id]
    for angle_name in ALL_ANGLE_NAMES:
        feats[f"{angle_name}__relevant"] = int(angle_name in relevant)

    return feats

# ---------------------------------------------------------------------------
# Sklearn-compatible imputer (must live here so joblib can unpickle it
# in both the training script and the inference server)
# ---------------------------------------------------------------------------

class ExerciseGroupImputer(BaseEstimator, TransformerMixin):
    """
    Fills NaN angle-stat columns using the per-exercise-group median from the
    training fold, falling back to the global training median when a group has
    no observed values (i.e. that angle is never measured by that exercise).
    Operates on DataFrames and preserves all columns.
    """

    def __init__(self, angle_stat_cols):
        self.angle_stat_cols = angle_stat_cols

    def fit(self, X, y=None):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.global_medians_ = df[self.angle_stat_cols].median()
        self.group_medians_  = df.groupby("exercise_id")[self.angle_stat_cols].median()
        return self

    def transform(self, X, y=None):
        df = (X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)).copy()
        for col in self.angle_stat_cols:
            if not df[col].isna().any():
                continue
            for ex_id in df["exercise_id"].unique():
                mask = (df["exercise_id"] == ex_id) & df[col].isna()
                if not mask.any():
                    continue
                group_val = (
                    self.group_medians_.loc[ex_id, col]
                    if ex_id in self.group_medians_.index
                    else np.nan
                )
                fill = group_val if not pd.isna(group_val) else self.global_medians_[col]
                df.loc[mask, col] = fill
        return df


# ---------------------------------------------------------------------------
# MediaPipe landmark → REHAB24-6 joint name mapping (for inference)
# ---------------------------------------------------------------------------
# MediaPipe Pose produces 33 landmarks indexed 0–32.
# REHAB24-6 uses SMPL/BVH joint names.  The mapping below is an anatomical
# approximation — see comments for each joint.

def mediapipe_to_joints(landmarks: np.ndarray) -> dict:
    """
    Convert MediaPipe Pose landmarks to the joint-name dict expected by
    joint_angle().

    Parameters
    ----------
    landmarks : np.ndarray, shape [33, 3]
        Normalised (x, y, z) landmarks from MediaPipe Pose, world or image
        coordinates — both work as long as they are consistent.

    Returns
    -------
    dict[str, np.ndarray]
        {joint_name: [x, y, z]} covering every joint referenced in ANGLE_CONFIGS.
    """
    lm = landmarks  # shape [33, 3]

    # Derived virtual joints
    mid_shoulders = (lm[11] + lm[12]) / 2   # Spine1 / Neck approximation
    mid_hips      = (lm[23] + lm[24]) / 2   # Hips

    return {
        # Axial
        "Spine1":       mid_shoulders,   # upper thorax — no direct MP landmark
        "Neck":         mid_shoulders,   # MP has no neck landmark; shoulders mid ≈ neck base
        "Hips":         mid_hips,

        # Upper-body left
        "LeftShoulder": lm[11],
        "LeftArm":      lm[13],   # elbow = distal end of upper arm bone
        "LeftForeArm":  lm[13],   # elbow = proximal end of forearm bone
        "LeftHand":     lm[15],   # wrist

        # Upper-body right
        "RightShoulder": lm[12],
        "RightArm":      lm[14],
        "RightForeArm":  lm[14],
        "RightHand":     lm[16],

        # Lower-body left
        "LeftUpLeg": lm[23],   # hip joint
        "LeftLeg":   lm[25],   # knee
        "LeftFoot":  lm[27],   # ankle

        # Lower-body right
        "RightUpLeg": lm[24],
        "RightLeg":   lm[26],
        "RightFoot":  lm[28],
    }


def extract_angles_mediapipe(landmarks: np.ndarray, exercise_id: int) -> dict:
    """
    Compute exercise angles directly from a single MediaPipe frame (or averaged
    over multiple frames supplied as shape [N, 33, 3]).

    For a single-frame inference call, wrap the landmarks in a batch dim first:
        landmarks = np.array([frame])   # shape [1, 33, 3]
    """
    if landmarks.ndim == 2:          # [33, 3] → treat as single frame
        landmarks = landmarks[None]  # [1, 33, 3]

    configs = ANGLE_CONFIGS[exercise_id]
    angles = {}
    for name, (a, v, b) in configs:
        # Build per-frame arrays for the three joints
        def _seq(joint_name):
            return np.stack([mediapipe_to_joints(lm)[joint_name] for lm in landmarks])

        angles[name] = joint_angle(_seq(a), _seq(v), _seq(b))

    return angles
