#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train the MLP correctness classifier on the REHAB24-6 dataset.

Run once (requires Kaggle auth):
    python scripts/train.py

Outputs written to api/model/:
    model.pkl        – trained MLPClassifier
    preprocessor.pkl – fitted ColumnTransformer
    ex_imputer.pkl   – fitted ExerciseGroupImputer
    threshold.txt    – optimal probability threshold (float)

Visualisations are written to model_visualization/ so you can inspect them
without re-training.
"""

import os
import sys

# Allow 'from api.features import ...' when run from the project root,
# or 'python scripts/train.py' from anywhere.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings

import kaggle

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, learning_curve, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay, classification_report,
    accuracy_score, precision_score, recall_score, f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier

from api.features import (
    ANGLE_CONFIGS, ALL_ANGLE_NAMES, EXERCISE_ANGLE_SET,
    joint_angle, extract_angles, aggregate_angles,
    ExerciseGroupImputer,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DATASET_DIR   = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR     = os.path.join(PROJECT_ROOT, "api", "model")
VIZ_DIR       = os.path.join(PROJECT_ROOT, "model_visualization")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(VIZ_DIR,   exist_ok=True)

RN_SEED = 42

# ---------------------------------------------------------------------------
# 1. Download & load data (runs only when needed)
# ---------------------------------------------------------------------------

kaggle.api.authenticate()
kaggle.api.dataset_download_files("mohamedkhapiry/rehab24-6", path=DATASET_DIR, unzip=True)
print("Data ready.")

segmentation_path = os.path.join(DATASET_DIR, "Segmentation.csv")
if not os.path.exists(segmentation_path):
    alt = os.path.join(DATASET_DIR, "rehab24-6", "Segmentation.csv")
    if os.path.exists(alt):
        segmentation_path = alt
    else:
        raise FileNotFoundError(f"Segmentation.csv not found under {DATASET_DIR}")

seg_df = pd.read_csv(
    segmentation_path, sep=";",
    dtype={"video_id": str, "exercise_id": int, "person_id": int,
           "correctness": int, "mocap_erroneous": int},
)

print("\nHead\n",             seg_df.head())
print("\nShape\n",            seg_df.shape)
print("\nTarget distribution\n", seg_df["correctness"].value_counts())
print("\nExercise breakdown\n",  seg_df.groupby("exercise_id")["correctness"].value_counts())

# ---------------------------------------------------------------------------
# 2. Load joint metadata
# ---------------------------------------------------------------------------

with open(os.path.join(DATASET_DIR, "marker_names.txt")) as f:
    marker_names = [line.strip() for line in f]

with open(os.path.join(DATASET_DIR, "joints_names.txt")) as f:
    joint_names_raw = [line.strip() for line in f]

joint_index = {
    entry.split(": ")[1]: int(entry.split(": ")[0])
    for entry in joint_names_raw
}

# ---------------------------------------------------------------------------
# 3. Remove erroneous MoCap recordings
# ---------------------------------------------------------------------------

seg_df = seg_df[seg_df["mocap_erroneous"] == 0].reset_index(drop=True)

# ---------------------------------------------------------------------------
# 4. Feature engineering helpers
# ---------------------------------------------------------------------------

def load_joint_file(video_id: str, exercise_id: int) -> np.ndarray:
    path = os.path.join(
        DATASET_DIR, "3d_markers", f"Ex{exercise_id}", f"{video_id}-30fps.npy"
    )
    return np.load(path)


def get_repetition_joints(row: pd.Series) -> np.ndarray:
    joints_all = load_joint_file(row["video_id"], row["exercise_id"])
    return joints_all[row["first_frame"]: row["last_frame"] + 1]


def build_feature_row(row: pd.Series) -> dict:
    joints = get_repetition_joints(row)
    ex_id  = row["exercise_id"]

    angle_dict = extract_angles(joints, ex_id, joint_index)
    feats      = aggregate_angles(angle_dict)

    # Binary relevance indicators — tell the model which angles are real
    # vs imputed for this exercise. Zero NaN here.
    relevant = EXERCISE_ANGLE_SET[ex_id]
    for angle_name in ALL_ANGLE_NAMES:
        feats[f"{angle_name}__relevant"] = int(angle_name in relevant)

    feats["exercise_id"]       = ex_id
    feats["cam17_orientation"] = row["cam17_orientation"]
    feats["exercise_subtype"]  = row["exercise_subtype"]
    feats["lights_on"]         = row["lights_on"]

    return feats


# ---------------------------------------------------------------------------
# 5. Build feature matrix
# ---------------------------------------------------------------------------

print("\nExtracting features for all repetitions...")
records = [build_feature_row(row) for _, row in seg_df.iterrows()]
feat_df = pd.DataFrame(records)
y       = seg_df["correctness"].values

print(f"Feature matrix: {feat_df.shape}")

cat_cols       = ["exercise_id", "cam17_orientation", "exercise_subtype"]
indicator_cols = [f"{n}__relevant" for n in ALL_ANGLE_NAMES]
num_cols       = [c for c in feat_df.columns if c not in cat_cols + ["lights_on"] + indicator_cols]
bin_cols       = ["lights_on"] + indicator_cols
angle_stat_cols = num_cols[:]

print("\nMissing values per column (before imputation):")
print(feat_df[num_cols].isnull().sum()[feat_df[num_cols].isnull().sum() > 0])

# ---------------------------------------------------------------------------
# 6. Visualisations
# ---------------------------------------------------------------------------

# --- Sample repetition joints ---
sample       = seg_df.iloc[0]
sample_jts   = get_repetition_joints(sample)
fig, axes    = plt.subplots(1, 3, figsize=(14, 4))
for ax, ci, coord in zip(axes, range(3), ["X", "Y", "Z"]):
    for ji, jn in enumerate(joint_names_raw):
        ax.plot(sample_jts[:, ji, ci], alpha=0.4, linewidth=0.8)
    ax.set_title(f"{coord} position over time\n(Ex{sample['exercise_id']}, rep {sample['repetition_number']})")
    ax.set_xlabel("Frame"); ax.set_ylabel(f"{coord} (cm)")
plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, "sample_rep_joints.png"))
plt.close()

# --- Joint angle distribution per exercise ---
# fig, axes = plt.subplots(2, 3, figsize=(15, 8))
# for ex_id in range(1, 7):
#     ax      = axes.flatten()[ex_id - 1]
#     mask    = seg_df["exercise_id"] == ex_id
#     ex_feat = feat_df[mask]
#     ex_lbl  = y[mask.values]
#     col     = next((c for c in ex_feat.columns if "__mean" in c), None)
#     if col:
#         ax.hist(ex_feat.loc[ex_lbl == 1, col], bins=15, alpha=0.6, label="Correct",   color="steelblue")
#         ax.hist(ex_feat.loc[ex_lbl == 0, col], bins=15, alpha=0.6, label="Incorrect", color="coral")
#         ax.set_title(f"Ex{ex_id}: {col}"); ax.legend(fontsize=8)
#         ax.set_xlabel("Mean angle (°)"); ax.set_ylabel("Count")
# plt.suptitle("Primary joint angle (mean) — correct vs incorrect", fontsize=13)
# plt.tight_layout()
# plt.savefig(os.path.join(VIZ_DIR, "joint_angle_dist.png"))
# plt.close()

# --- Feature correlation ---
plt.figure(figsize=(16, 12))
corr   = feat_df[num_cols].corr()
mask_u = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask_u, annot=False, cmap="coolwarm", center=0, linewidths=0.3, square=True)
plt.title("Feature correlation matrix (numeric features)")
plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, "feature_correlation.png"))
plt.close()

# --- Class balance ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.bar(["Incorrect (0)", "Correct (1)"], [np.sum(y == 0), np.sum(y == 1)],
        color=["coral", "steelblue"], edgecolor="white")
ax1.set_title("Global class balance"); ax1.set_ylabel("Count")
ex_bal = seg_df.groupby("exercise_id")["correctness"].value_counts().unstack()
ex_bal.plot(kind="bar", ax=ax2, color=["coral", "steelblue"])
ax2.set_title("Correct vs incorrect per exercise")
ax2.set_xlabel("Exercise ID"); ax2.legend(["Incorrect", "Correct"])
plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, "yes_no_dist.png"))
plt.close()

# --- Mean angle boxplots ---
mean_cols = [c for c in feat_df.columns if "__mean" in c and "__relevant" not in c]
fig, axes = plt.subplots(2, len(mean_cols) // 2 + 1, figsize=(18, 8))
for i, col in enumerate(mean_cols[: len(axes.flatten())]):
    ax   = axes.flatten()[i]
    data = [feat_df.loc[y == 0, col].dropna(), feat_df.loc[y == 1, col].dropna()]
    ax.boxplot(data, tick_labels=["Incorrect", "Correct"], patch_artist=True,
               boxprops=dict(facecolor="lightblue"))
    ax.set_title(col.replace("__mean", ""), fontsize=9); ax.set_ylabel("°")
for ax in axes.flatten()[len(mean_cols):]:
    ax.set_visible(False)
plt.suptitle("Mean joint angles — correct vs incorrect (all exercises)")
plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, "mean_joint_angles.png"))
plt.close()

# ---------------------------------------------------------------------------
# 7. Train / test split + preprocessing pipeline
# ---------------------------------------------------------------------------

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    feat_df, y, test_size=0.2, random_state=RN_SEED, stratify=y,
)

num_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),  # catches any residual NaN
    ("scaler",  StandardScaler()),
])
cat_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
    ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])
preprocessor = ColumnTransformer(transformers=[
    ("num", num_transformer, num_cols + bin_cols),
    ("cat", cat_transformer, cat_cols),
], remainder="drop")

ex_imputer       = ExerciseGroupImputer(angle_stat_cols=angle_stat_cols)
X_train_imputed  = ex_imputer.fit_transform(X_train_raw)
X_test_imputed   = ex_imputer.transform(X_test_raw)

X_train = preprocessor.fit_transform(X_train_imputed)
X_test  = preprocessor.transform(X_test_imputed)
print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")

# ---------------------------------------------------------------------------
# 8. Train model
# ---------------------------------------------------------------------------

EPOCHS = 500

model = MLPClassifier(
    hidden_layer_sizes=(2, 4, 8), activation="tanh",
    solver="sgd", learning_rate_init=0.01, momentum=0.9,
    max_iter=EPOCHS, random_state=RN_SEED, batch_size=64,
)

# Full CV pipeline — preprocessor re-fit per fold, no leakage.
cv_pipeline = Pipeline([
    ("ex_imputer",   ExerciseGroupImputer(angle_stat_cols=angle_stat_cols)),
    ("preprocessor", preprocessor),
    ("clf",          model),
])

k_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RN_SEED)
cv_scores = cross_val_score(cv_pipeline, feat_df, y, cv=k_folds, scoring="accuracy")
print(f"\nCV accuracy: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")

# K-fold plot
plt.figure(figsize=(8, 5))
plt.plot(cv_scores, marker="o")
plt.title("Cross-validation accuracy per fold")
plt.xlabel("Fold"); plt.ylabel("Accuracy"); plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, "k-fold_res.png"))
plt.close()

# Train with partial_fit for history capture
classes = np.unique(y_train)
history = []
for epoch in range(EPOCHS):
    model.partial_fit(X_train, y_train, classes=classes)
    pred = model.predict(X_train)
    history.append(accuracy_score(y_train, pred))

# ---------------------------------------------------------------------------
# 9. Threshold selection
# ---------------------------------------------------------------------------

pos_idx   = list(model.classes_).index(1)
proba_pos = model.predict_proba(X_test)[:, pos_idx]

best = None  # (f1, threshold, acc, prec, rec)
for t in np.linspace(0.05, 0.95, 91):
    preds = (proba_pos >= t).astype(int)
    acc   = accuracy_score(y_test,  preds)
    prec  = precision_score(y_test, preds, pos_label=1, zero_division=0)
    rec   = recall_score(y_test,    preds, pos_label=1, zero_division=0)
    f1    = f1_score(y_test,        preds, pos_label=1, zero_division=0)
    if acc >= 0.80 and prec >= 0.50 and rec >= 0.50 and f1 >= 0.50:
        if best is None or f1 > best[0]:
            best = (f1, t, acc, prec, rec)

if best is None:
    print("No threshold met all constraints; falling back to best F1.")
    best_t = max(
        np.linspace(0.05, 0.95, 91),
        key=lambda t: f1_score(y_test, (proba_pos >= t).astype(int), pos_label=1, zero_division=0),
    )
else:
    f1, best_t, acc, prec, rec = best
    print(f"Chosen t={best_t:.2f} | acc={acc:.3f} prec={prec:.3f} rec={rec:.3f} f1={f1:.3f}")

y_pred = (proba_pos >= best_t).astype(int)

# ---------------------------------------------------------------------------
# 10. Evaluation plots
# ---------------------------------------------------------------------------

# Confusion matrix
cm       = confusion_matrix(y_test, y_pred)
cm_disp  = ConfusionMatrixDisplay(cm, display_labels=model.classes_)
fig, ax  = plt.subplots()
cm_disp.plot(ax=ax, cmap="cool")
ax.set_title("MLP — Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, "confusion_matrix.png"))
plt.close()
print("\nConfusion matrix:\n", cm)
print("\nClassification report:\n", classification_report(y_test, y_pred))

# Training accuracy history
plt.figure(figsize=(10, 5))
plt.plot(history, color="steelblue")
plt.xlabel("Epoch"); plt.ylabel("Train accuracy")
plt.title("Training accuracy over epochs"); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, "training_history.png"))
plt.close()

# Learning curve (on already-preprocessed data — no further imputation needed)
X_all = preprocessor.transform(ex_imputer.transform(feat_df))
train_sizes, train_scores, val_scores = learning_curve(
    model, X_all, y, cv=5,
    train_sizes=np.linspace(0.1, 1.0, 10),
    scoring="accuracy", n_jobs=-1, random_state=RN_SEED,
)
plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_scores.mean(1), label="Train",      color="blue")
plt.plot(train_sizes, val_scores.mean(1),   label="Validation", color="magenta")
plt.fill_between(train_sizes,
                 train_scores.mean(1) - train_scores.std(1),
                 train_scores.mean(1) + train_scores.std(1), alpha=0.1, color="blue")
plt.fill_between(train_sizes,
                 val_scores.mean(1) - val_scores.std(1),
                 val_scores.mean(1) + val_scores.std(1), alpha=0.1, color="magenta")
plt.xlabel("Training set size"); plt.ylabel("Accuracy")
plt.title("Learning curve"); plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, "learning_curve.png"))
plt.close()

# ---------------------------------------------------------------------------
# 11. Save artifacts
# ---------------------------------------------------------------------------

joblib.dump(model,        os.path.join(MODEL_DIR, "model.pkl"))
joblib.dump(preprocessor, os.path.join(MODEL_DIR, "preprocessor.pkl"))
joblib.dump(ex_imputer,   os.path.join(MODEL_DIR, "ex_imputer.pkl"))

with open(os.path.join(MODEL_DIR, "threshold.txt"), "w") as f:
    f.write(str(best_t))

# Save column schema so the inference server can reconstruct the DataFrame
import json
schema = {
    "num_cols":        num_cols,
    "bin_cols":        bin_cols,
    "cat_cols":        cat_cols,
    "angle_stat_cols": angle_stat_cols,
    "indicator_cols":  indicator_cols,
    "all_angle_names": ALL_ANGLE_NAMES,
}
with open(os.path.join(MODEL_DIR, "schema.json"), "w") as f:
    json.dump(schema, f, indent=2)

print(f"\nArtifacts saved to {MODEL_DIR}/")
print("  model.pkl, preprocessor.pkl, ex_imputer.pkl, threshold.txt, schema.json")
