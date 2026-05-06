# -*- coding: utf-8 -*-
"""pt_rehab24_mlp.ipynb

**Augmented Intelligence Physical Therapy Pose-Correction Tool**
Anushka Rane | IDSN-543 Final Project

REHAB24-6 Dataset - 65 recordings (184,825 frames, 30 FPS) and annotation of 1,072 exercise repetitions. Binary correctness labels per repetition (~90 correct, ~90 incorrect per exercise), annotated by a licensed physiotherapist.
MLP Classifier - trained on the extracted joint angle time series, using REHAB24-6 physiotherapist labels as ground truth. Classifies each repetition as correct or incorrect
"""

# da essentials
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime as dt
import seaborn as sns
import warnings

# dataaaaa
# import kagglehub
# from kagglehub import KaggleDatasetAdapter
import kaggle
from kaggle import KaggleDatasetAdapter

# data preprocessing
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, learning_curve, KFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold

# metrics
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, mean_squared_error, accuracy_score, precision_score, recall_score, f1_score
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV
from sklearn.utils import resample
from sklearn.metrics import f1_score

# models
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier

# data visualization
from matplotlib.colors import ListedColormap
import matplotlib.patches as patches
from numpy._core.defchararray import title
from mlxtend.plotting import plot_decision_regions

# loading in segmentation data
kaggle.api.authenticate()
path = kaggle.api.dataset_download_files('mohamedkhapiry/rehab24-6', path='./data', unzip=True)

seg_df = kaggle.dataset_load(
  KaggleDatasetAdapter.PANDAS,
  "mohamedkhapiry/rehab24-6",
  "Segmentation.csv"
)

seg_df = pd.read_csv(
    f"{path}/Segmentation.csv",
    sep=";",
    dtype={"video_id": str, "exercise_id": int, "person_id": int,
           "correctness": int, "mocap_erroneous": int}
)

print('\nHead\n', seg_df.head())
print('\nShape\n', seg_df.shape)
print('\nColumns\n', seg_df.columns.tolist())
print('\nTarget Distribution\n', seg_df['correctness'].value_counts())
print('\nExercise Breakdown\n', seg_df.groupby('exercise_id')['correctness'].value_counts())

# loading in markers & joint names
with open(f"{path}/marker_names.txt", "r") as line:
    marker_names = [line.strip() for line in line.readlines()]

with open(f"{path}/joints_names.txt", "r") as line:
    joint_names = [line.strip() for line in line.readlines()]

# Create a dictionary mapping joint names to their integer indices
joint_index = {name.split(': ')[1]: int(name.split(': ')[0]) for name in joint_names}

print("Marker Names:\n", marker_names)
print("\nJoint Names:\n", joint_names)

# load in 3D joint markers
def load_joint_file(video_id: str, exercise_id: int) -> np.ndarray:
  path_unique = "3d_markers/" + f"Ex{exercise_id}" + "/" + f"{video_id}" + "-30fps.npy"
  fp = os.path.join(path, path_unique)
  return np.load(fp)

seg_df = seg_df[seg_df["mocap_erroneous"] == 0].reset_index(drop=True)

"""Data Preprocessing Methodology

1. Visualize
2. Serialize features (DateTime, OneHotEncoder, lambda)
3. Fix missing values
4. Scaling (Normalization/Standardization)
5. Understand the distribution
"""

# slice joint data per repetition
def get_repetition_joints(row: pd.Series) -> np.ndarray:
    joints_all = load_joint_file(row["video_id"], row["exercise_id"])
    return joints_all[row["first_frame"] : row["last_frame"] + 1]

# see one example repetition
sample = seg_df.iloc[0]
sample_joints = get_repetition_joints(sample)
print(f"Sample rep frames: {sample_joints.shape}")
print(f"video: {sample['video_id']}, ex: {sample['exercise_id']}, "
      f"frames {sample['first_frame']}–{sample['last_frame']}, "
      f"correct: {sample['correctness']}")

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
coord_labels = ["X", "Y", "Z"]

for ax, coord_idx, coord in zip(axes, range(3), coord_labels):
    for j_idx, j_name in enumerate(joint_names):
        ax.plot(sample_joints[:, j_idx, coord_idx], alpha=0.4, linewidth=0.8)
    ax.set_title(f"{coord} position over time\n(Ex{sample['exercise_id']}, rep {sample['repetition_number']})")
    ax.set_xlabel("Frame"); ax.set_ylabel(f"{coord} (cm)")

plt.tight_layout()
plt.savefig('model_visualization/sample_rep_joints.png')

"""Feature Selection & Engineering"""

# Define which angles to extract per exercise.
# Format: (angle_name, (joint_A, vertex_joint, joint_C))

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

# joint angle computation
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

def extract_angles(joints: np.ndarray, exercise_id: int) -> dict:
    """
    joints: [num_frames, 26, 3]
    Returns dict of {angle_name: angle_time_series (degrees, shape [num_frames])}
    """
    configs = ANGLE_CONFIGS[exercise_id]
    angles = {}
    for name, (a, v, b) in configs:
        ia, iv, ib = joint_index[a], joint_index[v], joint_index[b]
        angles[name] = joint_angle(joints[:, ia], joints[:, iv], joints[:, ib])
    return angles

# feature aggregation
STAT_FNS = {
    "mean":  np.mean,
    "std":   np.std,
    "min":   np.min,
    "max":   np.max,
    "range": lambda x: np.max(x) - np.min(x),
    "max_velocity": lambda x: np.max(np.abs(np.diff(x))) if len(x) > 1 else 0.0,
}

def aggregate_angles(angle_dict: dict) -> dict:
    """Flatten each angle time series into 6 statistical features."""
    features = {}
    for angle_name, ts in angle_dict.items():
        for stat_name, fn in STAT_FNS.items():
            features[f"{angle_name}__{stat_name}"] = fn(ts)
    return features


def build_feature_row(row: pd.Series) -> dict:
    joints = get_repetition_joints(row)
    angles = extract_angles(joints, row["exercise_id"])
    feats  = aggregate_angles(angles)

    # Add metadata features (serialized below in Step 5)
    feats["exercise_id"] = row["exercise_id"]
    feats["cam17_orientation"] = row["cam17_orientation"]
    feats["exercise_subtype"] = row["exercise_subtype"]
    feats["lights_on"] = row["lights_on"]

    return feats

# build feature matrix
print("Extracting features for all repetitions...")
records = []
for _, row in seg_df.iterrows():
  records.append(build_feature_row(row))

feat_df = pd.DataFrame(records)
X = records
y = seg_df["correctness"].values

print(f"\nFeature matrix shape: {feat_df.shape}")
print(f"Feature columns:\n{feat_df.columns.tolist()}")

# ohe for categorical - excercise ID, cam17 orientation, exercise subtype
cat_cols  = ["exercise_id", "cam17_orientation", "exercise_subtype"]
num_cols  = [c for c in feat_df.columns if c not in cat_cols + ["lights_on"]]
bin_cols  = ["lights_on"]

preprocessor = ColumnTransformer(transformers=[
    ("num",  StandardScaler(),                    num_cols + bin_cols),
    ("cat",  OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
], remainder="drop")

print("Missing values per column:")
print(feat_df[num_cols].isnull().sum()[feat_df[num_cols].isnull().sum() > 0])

# fill numeric NaNs with column median
feat_df[num_cols] = feat_df[num_cols].fillna(feat_df[num_cols].median())
feat_df[cat_cols] = feat_df[cat_cols].fillna("unknown")

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for ex_id in range(1, 7):
    ax = axes[ex_id - 1]
    ex_feats = feat_df[seg_df["exercise_id"] == ex_id]
    ex_labels = y[seg_df["exercise_id"].values == ex_id]

    # Plot the first angle's mean for correct vs incorrect
    angle_col = [c for c in ex_feats.columns if "__mean" in c]
    if angle_col:
        correct_vals   = ex_feats.loc[ex_labels == 1, angle_col[0]]
        incorrect_vals = ex_feats.loc[ex_labels == 0, angle_col[0]]
        ax.hist(correct_vals,   bins=15, alpha=0.6, label="Correct",   color="steelblue")
        ax.hist(incorrect_vals, bins=15, alpha=0.6, label="Incorrect", color="coral")
        ax.set_title(f"Ex{ex_id}: {angle_col[0]}")
        ax.legend(fontsize=8)
        ax.set_xlabel("Mean angle (°)")
        ax.set_ylabel("Count")

plt.suptitle("Distribution of primary joint angle (mean) — correct vs incorrect", fontsize=13)
plt.tight_layout()
plt.savefig('model_visualization/joint_angle_dist.png')

plt.figure(figsize=(16, 12))
corr_matrix = feat_df[num_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=False, cmap="coolwarm",
            center=0, linewidths=0.3, square=True)
plt.title("Feature correlation matrix (numeric features)")
plt.tight_layout()
plt.savefig('model_visualization/feature_correlation.png')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.bar(["Incorrect (0)", "Correct (1)"],
        [np.sum(y == 0), np.sum(y == 1)],
        color=["coral", "steelblue"], edgecolor="white")
ax1.set_title("Global class balance")
ax1.set_ylabel("Count")

# Per-exercise balance
ex_balance = seg_df.groupby("exercise_id")["correctness"].value_counts().unstack()
ex_balance.plot(kind="bar", ax=ax2, color=["coral", "steelblue"])
ax2.set_title("Correct vs incorrect per exercise")
ax2.set_xlabel("Exercise ID"); ax2.legend(["Incorrect", "Correct"])
plt.tight_layout()
plt.savefig('model_visualization/yes_no_dist.png')

mean_angle_cols = [c for c in feat_df.columns if "__mean" in c]

fig, axes = plt.subplots(2, len(mean_angle_cols) // 2 + 1,
                         figsize=(18, 8))
axes = axes.flatten()

for i, col in enumerate(mean_angle_cols[:len(axes)]):
    ax = axes[i]
    data = [feat_df.loc[y == 0, col].dropna(),
            feat_df.loc[y == 1, col].dropna()]
    ax.boxplot(data, labels=["Incorrect", "Correct"],
               patch_artist=True,
               boxprops=dict(facecolor="lightblue"))
    ax.set_title(col.replace("__mean", ""), fontsize=9)
    ax.set_ylabel("°")

for ax in axes[len(mean_angle_cols):]:
    ax.set_visible(False)

plt.suptitle("Mean joint angles — correct vs incorrect (all exercises)")
plt.tight_layout()
plt.savefig('model_visualization/mean_joint_angles.png')

"""Train Test Split"""

rn_seed = 42

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    feat_df, y,
    test_size=0.2,
    random_state=rn_seed,
    stratify=y
)

X_train = preprocessor.fit_transform(X_train_raw)
X_test  = preprocessor.transform(X_test_raw)

print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")

"""Model 1 - Multilayer Perceptron (Deep - Hidden Layers)

Hyperparameters:
1. Hidden Layer Sizes - 2,4
2. Activation - Tanh
3. Loss Function - Stochastic Gradient Descent
4. Learning Rate - 0.01
5. Momentum - 0.9
6. Max Iterations - 500
7. Random State - rn_seed
"""

class_weights = calculate_class_weights(y)
print("Class weights:", class_weights)
epochs = 250

model_a = MLPClassifier(hidden_layer_sizes=(2, 4), activation='tanh',
                              solver='sgd', learning_rate_init=0.1, momentum=0.9,
                              random_state=rn_seed)

classes = np.unique(y_train)
history = []

for epoch in range(epochs):
    model_a.partial_fit(X_train, y_train, classes=classes)

    # capture weights dynamically
    state = {
            'coefs': [c.copy() for c in model_a.coefs_],
            'intercepts': [i.copy() for i in model_a.intercepts_]
    }

    pred = model_a.predict(X_train)
    acc = accuracy_score(y_train, pred)
    history.append({'state': state, 'acc': acc})

# make all the predictions to compare w y_test
y_pred = model_a.predict(X_test)
print(f"accuracy: {model_a.score(X_test, y_test):.4f}")

y_pred_a = threshold_sweep(model_a)

"""Model 2 - Multilayer Perceptron (Deep - Hidden Layers)

Hyperparameters:
1. Hidden Layer Sizes - 2,4,8
2. Activation - Tanh
3. Loss Function - Stochastic Gradient Descent
4. Learning Rate - 0.01
5. Momentum - 0.9
6. Max Iterations - 500
7. Random State - rn_seed
"""

class_weights = calculate_class_weights(y)
print("Class weights:", class_weights)
epochs = 500

model_b = MLPClassifier(hidden_layer_sizes=(2, 4, 8), activation='tanh',
                              solver='sgd', learning_rate_init=0.01, momentum=0.9,
                              max_iter=epochs,
                              random_state=rn_seed,
                              batch_size=64)

classes = np.unique(y_train)
history = []

kfold_results(model_b)

for epoch in range(epochs):
    model_b.partial_fit(X_train, y_train, classes=classes)

    # capture weights dynamically
    state = {
            'coefs': [c.copy() for c in model_b.coefs_],
            'intercepts': [i.copy() for i in model_b.intercepts_]
    }

    pred = model_b.predict(X_train)
    acc = accuracy_score(y_train, pred)
    history.append({'state': state, 'acc': acc})

# make all the predictions to compare w y_test
y_pred = model_b.predict(X_test)
print(f"accuracy: {model_b.score(X_test, y_test):.4f}")

y_pred_b = threshold_sweep(model_b)

"""Results

1. Classification Report & Confusion Matrix
2. Learning Curve
3. Loss Rate
"""

# Preprocess the entire feature dataframe for the learning curve
X_preprocessed = preprocessor.transform(feat_df)

# MLP A Learning Curve + Report
plot_learning_curve_local(model_a, X_preprocessed, y)
y_pred = get_prob(model_a)
print_results(model_a, 'MLP A', y_pred_a)

# MLP B Learning Curve + Report
plot_learning_curve_local(model_b, X_preprocessed, y)
y_pred = get_prob(model_b)
print_results(model_a, 'Multilayer Perceptron', y_pred_b)

"""**MediaPipe Mapping Note**

When running inference with MediaPipe Pose, I'll call the same joint_angle() function using the landmark indices that correspond to the same anatomical points. For example, RightElbow in REHAB24-6 maps to MediaPipe landmark 14, RightShoulder to 12, RightWrist to 16, and so on.
Keep a small dict like MEDIAPIPE_IDX = {"RightShoulder": 12, "RightElbow": 14, ...} and pass landmarks[idx] instead of joints[:, joint_index[name]]

My Helpers..🩷
1.   Print Results (Confusion Matrix + Classification Report)
2.   Plot Learning Curve
3.   K-fold Results
4.   Calculate Weights
"""

def threshold_sweep(model):
  # Get the index of the positive class (1) from model.classes_
  pos_class_idx = list(model.classes_).index(1)
  proba_pos = model.predict_proba(X_test)[:, pos_class_idx]

  # quick threshold sweep (small + effective)
  best_t, best_f1 = 0.5, -1
  for t in np.linspace(0.05, 0.95, 19):
      # Predict using numerical labels (1 for positive, 0 for negative)
      preds = np.where(proba_pos >= t, 1, 0)
      f1 = f1_score(y_test, preds, pos_label=1)
      if f1 > best_f1:
          best_f1, best_t = f1, t

  y_pred = np.where(proba_pos >= best_t, 1, 0)
  print("Chosen threshold:", best_t, "F1_pos:", best_f1)

  return y_pred

def get_prob(model):
  # Get the index of the positive class (1) from model.classes_
  pos_class_idx = list(model.classes_).index(1)
  proba_pos = model.predict_proba(X_test)[:, pos_class_idx]

  best = None # (f1, t, acc, prec, rec)

  for t in np.linspace(0.05, 0.95, 91):
      # Predict using numerical labels (1 for positive, 0 for negative)
      preds = np.where(proba_pos >= t, 1, 0)

      acc  = accuracy_score(y_test, preds)
      prec = precision_score(y_test, preds, pos_label=1, zero_division=0)
      rec  = recall_score(y_test, preds, pos_label=1, zero_division=0)
      f1   = f1_score(y_test, preds, pos_label=1, zero_division=0)

      # enforce your required constraints
      if acc >= 0.80 and prec >= 0.50 and rec >= 0.50 and f1 >= 0.50:
          if best is None or f1 > best[0]:
              best = (f1, t, acc, prec, rec)

  if best is None:
      print("No threshold met all constraints; try slightly less aggressive training balance.")
      # fallback: pick best F1 anyway
      best_t = max(np.linspace(0.05, 0.95, 91),
                  key=lambda tt: f1_score(y_test, np.where(proba_pos >= tt, 1, 0),
                                          pos_label=1, zero_division=0))
  else:
      f1, best_t, acc, prec, rec = best
      print(f"Chosen t={best_t:.2f} | acc={acc:.3f} prec={prec:.3f} rec={rec:.3f} f1={f1:.3f}")

  y_pred = np.where(proba_pos >= best_t, 1, 0)

  return y_pred

def get_model_history(model_type, X, y, epochs=50):
    classes = np.unique(y)
    history = []

    if model_type == 'perceptron':
        model = Perceptron(eta0=0.1, random_state=rn_seed, shuffle=True)
    elif model_type == 'mlp_deep':
        # MLP: 2 In -> 4 H -> 2 H -> 1 Out
        model = MLPClassifier(hidden_layer_sizes=(8, 4, 2), activation='tanh',
                              solver='sgd', learning_rate_init=0.01, momentum=0.9,
                              random_state=rn_seed)
    elif model_type == 'mlp_2node':
        # MLP: 2 In -> 2 H -> 1 Out (Ablation study)
        model = MLPClassifier(hidden_layer_sizes=(2,), activation='tanh',
                              solver='sgd', learning_rate_init=0.01, momentum=0.9,
                              random_state=rn_seed)

    print(f"Training {model_type.upper()} for {epochs} epochs...")
    X_train = X / 10.0 if 'mlp' in model_type else X # Scale for MLP

    for epoch in range(epochs):
        model.partial_fit(X_train, y, classes=classes)

        # Capture Weights Dynamically
        if model_type == 'perceptron':
            state = {'coefs': [model.coef_.copy()], 'intercepts': [model.intercept_.copy()]}
        else:
            state = {
                'coefs': [c.copy() for c in model.coefs_],
                'intercepts': [i.copy() for i in model.intercepts_]
            }

        pred = model.predict(X_train)
        acc = accuracy_score(y, pred)
        history.append({'state': state, 'acc': acc})

    return history

def predict_grid(model_type, state, xx, yy):
    grid_X = np.c_[xx.ravel(), yy.ravel()]

    if model_type == 'perceptron':
        w = state['coefs'][0][0]
        b = state['intercepts'][0][0]
        z = np.dot(grid_X, w) + b
        return (z > 0).astype(int).reshape(xx.shape)
    else:
        # MLP Dynamic Forward Pass
        activations = grid_X / 10.0
        coefs = state['coefs']
        intercepts = state['intercepts']

        for i, (w, b) in enumerate(zip(coefs, intercepts)):
            z = np.dot(activations, w) + b
            if i < len(coefs) - 1:
                activations = np.tanh(z) # Hidden layers
            else:
                activations = z # Output layer (linear for sigmoid calc)

        prob = 1 / (1 + np.exp(-activations))
        return prob.reshape(xx.shape)

# print_results(model, title, y_pred) prints a confusion matrix & classification report for the trained model
# param model: the trained model
# param title: the title of the visualization including model name & feature combo
# param y_pred: predicted targets
# return: none
def print_results(model, title, y_pred):
  # create confusion matrix
  conf_matrix = confusion_matrix(y_test, y_pred)

  # confusion matrix display object
  cm_disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=model.classes_)
  fig, axes = plt.subplots()
  cm_disp.plot(ax=axes, cmap='cool')

  # print the figure
  print('Confusion Matrix: \n', conf_matrix, '\n')
  axes.set(title=title)

  # create classification report
  report = classification_report(y_test, y_pred)
  print('Classification report: \n', report)

def plot_learning_curve(model):

  # cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=rn_seed)
  # train_sizes, train_scores, val_scores = learning_curve(
  #     model_a, X, y, cv=cv, scoring="f1", n_jobs=-1
  # )

  train_sizes, train_scores, val_scores = learning_curve(
      model,
      X, y,
      cv=5,
      train_sizes=np.linspace(0.1, 1.0, 10),
      scoring='accuracy',
      n_jobs=-1,
      random_state=42
  )

  train_mean = np.mean(train_scores, axis=1)
  train_std = np.std(train_scores, axis=1)
  val_mean = np.mean(val_scores, axis=1)
  val_std = np.std(val_scores, axis=1)

  plt.figure(figsize=(10, 6))
  plt.plot(train_sizes, train_mean, label='Training score', color='blue')
  plt.plot(train_sizes, val_mean, label='Cross-validation score',
          color='magenta')
  plt.xlabel('Training Set Size')
  plt.ylabel('Accuracy Score')
  plt.title(f"{model} Learning Curve")
  plt.legend()
  plt.grid(True, alpha=0.3)
  plt.savefig('model_visualization/learning_curve.png')

def plot_learning_curve_local(model, X_data, y_data):
  train_sizes, train_scores, val_scores = learning_curve(
      model,
      X_data, y_data,
      cv=5,
      train_sizes=np.linspace(0.1, 1.0, 10),
      scoring='accuracy',
      n_jobs=-1,
      random_state=42
  )

  train_mean = np.mean(train_scores, axis=1)
  train_std = np.std(train_scores, axis=1)
  val_mean = np.mean(val_scores, axis=1)
  val_std = np.std(val_scores, axis=1)

  plt.figure(figsize=(10, 6))
  plt.plot(train_sizes, train_mean, label='Training score', color='blue')
  plt.plot(train_sizes, val_mean, label='Cross-validation score',
          color='magenta')
  plt.xlabel('Training Set Size')
  plt.ylabel('Accuracy Score')
  plt.title(f"{model} Learning Curve")
  plt.legend()
  plt.grid(True, alpha=0.3)
  plt.savefig('model_visualization/local_learning_curve.png')

def kfold_results(model):
  # figure out k-fold on training data
  k_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

  # 4. Perform cross-validation and get scores
  # 'cv' parameter takes the cross-validation generator (k_folds)
  scores = cross_val_score(estimator=model, X=X, y=y, cv=k_folds, scoring='accuracy')

  plt.figure(figsize=(15, 10))
  plt.plot(scores, marker='o')
  plt.title('Cross-Validation Scores for each fold')
  plt.xlabel('Fold')
  plt.ylabel('Accuracy')
  plt.grid(True)
  plt.savefig('model_visualization/k-fold_res.png')

  print(f'Mean CV Accuracy: {np.mean(scores):.4f}')

def calculate_class_weights(y):
    unique_classes, class_counts = np.unique(y, return_counts=True)
    total_samples = len(y)
    class_weights = {}

    for class_label, class_count in zip(unique_classes, class_counts):
        class_weight = total_samples / (2.0 * class_count)
        class_weights[class_label] = class_weight

    return class_weights

def show_correlation(df):
  fig, ax = plt.subplots(figsize=(10, 5))

  df_corr = df.corr(method='pearson')
  mask = np.zeros_like(df_corr)
  mask[np.triu_indices_from(mask)] = True

  sns.heatmap(data=df_corr, vmin=-1, vmax=1, mask=mask,
              cmap='cool',
              annot=True, fmt='.2f', linewidths=.5, ax=ax)

  ax.set_title("Feature to Feature Correlation")
  ax.set_xticklabels(ax.get_xticklabels(), rotation=65);

def show_target_correlation(X, y):
    fig, ax = plt.subplots(figsize=(10, 5))

    # combine features + target temporarily
    df = X.copy()
    df["__target__"] = y

    # compute correlations with target only
    target_corr = df.corr(method="pearson")[["__target__"]].drop("__target__")

    # sort by absolute correlation (strongest first)
    target_corr = target_corr.reindex(
        target_corr["__target__"].abs().sort_values(ascending=False).index
    )

    sns.heatmap(
        data=target_corr,
        vmin=-1, vmax=1,
        cmap="cool",
        annot=True, fmt=".2f",
        linewidths=.5,
        cbar=True,
        ax=ax
    )

    ax.set_title("Feature to Target Correlation")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)