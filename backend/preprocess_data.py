
# ============================================================
# FLOWKNOW - DATA PREPROCESSING
# ============================================================

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "flowknow_dataset.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "processed"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. FEATURES AND TARGET
# ============================================================

feature_columns = [
    "cycle_length",
    "period_duration",
    "acne",
    "fatigue",
    "mood_changes",
    "weight_changes",
    "hair_changes",
    "cramps",
    "stress_level"
]

target_column = "classification"

expected_classes = [
    "PCOS-associated",
    "Regular",
    "Stress-associated",
    "Thyroid-associated"
]


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("\n========================================")
print("FLOWKNOW DATA PREPROCESSING")
print("========================================")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

print("\nLoading dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ============================================================
# 4. VALIDATE DATASET
# ============================================================

required_columns = feature_columns + [target_column]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if df[required_columns].isnull().any().any():
    raise ValueError(
        "Dataset contains missing values. "
        "Please check the CSV file."
    )

# Identical feature vectors must never be split across train/validation/test.
# Feature vectors with contradictory labels are excluded as ambiguous.
rows_before_deduplication = len(df)
conflicting_feature_groups = (
    df.groupby(feature_columns, dropna=False)[target_column]
    .nunique()
    .loc[lambda counts: counts > 1]
    .index
)
conflicting_duplicate_groups = len(conflicting_feature_groups)
if conflicting_duplicate_groups:
    feature_index = pd.MultiIndex.from_frame(df[feature_columns])
    df = df.loc[~feature_index.isin(conflicting_feature_groups)].copy()
df = df.drop_duplicates(subset=feature_columns, keep="first").reset_index(drop=True)
print(
    f"Removed {rows_before_deduplication - len(df)} duplicate feature rows; "
    f"{conflicting_duplicate_groups} duplicate feature groups had conflicting labels."
)

for column in feature_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="raise"
    )

binary_features = [
    "acne", "fatigue", "mood_changes", "weight_changes",
    "hair_changes", "cramps",
]
if not df[binary_features].isin([0, 1]).all().all():
    raise ValueError("Binary symptom features must contain only 0 or 1.")
if (df[["cycle_length", "period_duration"]] <= 0).any().any():
    raise ValueError("Cycle length and period duration must be positive.")
if not df["stress_level"].between(0, 10).all():
    raise ValueError("Stress level must be between 0 and 10.")

actual_classes = sorted(
    df[target_column].astype(str).unique().tolist()
)

if actual_classes != sorted(expected_classes):
    raise ValueError(
        f"Unexpected classes found: {actual_classes}"
    )

if len(df) < 40:
    raise ValueError(
        "Dataset is too small for the selected split."
    )

print("\nDataset validation completed!")

print("\nClass distribution:")
print(df[target_column].value_counts().sort_index())


# ============================================================
# 5. SEPARATE FEATURES AND TARGET
# ============================================================

X = df[feature_columns].astype(np.float32)

y = df[target_column].astype(str).to_numpy()

print("\nFeatures separated successfully!")

print("Number of features:", len(feature_columns))


# ============================================================
# 6. ENCODE TARGET LABELS
# ============================================================

label_encoder = LabelEncoder()
# Known project labels establish stable class order without deriving the
# encoder from held-out examples.
label_encoder.fit(expected_classes)
y_encoded = label_encoder.transform(y)

class_names = label_encoder.classes_

print("\nClass encoding:")

for index, class_name in enumerate(class_names):
    print(f"{class_name} = {index}")


# ============================================================
# 7. SPLIT DATASET
# 70% TRAINING
# 15% VALIDATION
# 15% TESTING
# ============================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y_encoded,
    test_size=0.30,
    random_state=42,
    stratify=y_encoded
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nDataset split completed!")

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))
print("Split percentages:", f"{len(X_train) / len(df):.1%} train, "
      f"{len(X_val) / len(df):.1%} validation, {len(X_test) / len(df):.1%} test")


# ============================================================
# 8. CHECK CLASS DISTRIBUTION IN EACH SPLIT
# ============================================================

print("\nClass distribution in each split:")

for split_name, labels in [
    ("Training", y_train),
    ("Validation", y_val),
    ("Testing", y_test)
]:

    print(f"\n{split_name}:")

    for class_index, class_name in enumerate(class_names):
        count = np.sum(labels == class_index)
        print(f"{class_name}: {count}")


# ============================================================
# 9. FEATURE SCALING
# Fit only on training data to avoid data leakage.
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_val_scaled = scaler.transform(X_val)

X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling completed!")


# ============================================================
# 10. RESHAPE DATA FOR GRU
# ============================================================

# Current dataset has one record per sample.
# Therefore, each sample has one timestep and nine features.
#
# Shape:
# (samples, timesteps, features)

TIMESTEPS = 1

X_train_gru = X_train_scaled.reshape(
    X_train_scaled.shape[0],
    TIMESTEPS,
    len(feature_columns)
)

X_val_gru = X_val_scaled.reshape(
    X_val_scaled.shape[0],
    TIMESTEPS,
    len(feature_columns)
)

X_test_gru = X_test_scaled.reshape(
    X_test_scaled.shape[0],
    TIMESTEPS,
    len(feature_columns)
)

print("\nGRU reshaping completed!")

print("Training shape:", X_train_gru.shape)
print("Validation shape:", X_val_gru.shape)
print("Testing shape:", X_test_gru.shape)


# ============================================================
# 11. SAVE SCALER AND LABEL ENCODER
# ============================================================

scaler_path = os.path.join(
    OUTPUT_DIR,
    "scaler.pkl"
)

encoder_path = os.path.join(
    OUTPUT_DIR,
    "label_encoder.pkl"
)

joblib.dump(scaler, scaler_path)

joblib.dump(label_encoder, encoder_path)


# ============================================================
# 12. SAVE PROCESSED DATA
# ============================================================

processed_path = os.path.join(
    OUTPUT_DIR,
    "flowknow_processed.npz"
)

np.savez_compressed(
    processed_path,

    X_train=X_train_gru,
    y_train=y_train,

    X_val=X_val_gru,
    y_val=y_val,

    X_test=X_test_gru,
    y_test=y_test,

    feature_columns=np.array(feature_columns),

    class_names=class_names
)


# ============================================================
# 13. FINAL OUTPUT
# ============================================================

print("\n========================================")
print("PREPROCESSING COMPLETED SUCCESSFULLY!")
print("========================================")

print("\nFiles created:")

print("1. flowknow_processed.npz")
print("2. scaler.pkl")
print("3. label_encoder.pkl")

print("\nProcessed data location:")
print(OUTPUT_DIR)

print("\nFinal dataset shapes:")
print("Training:", X_train_gru.shape)
print("Validation:", X_val_gru.shape)
print("Testing:", X_test_gru.shape)

print("\nFlowKnow data is ready for GRU training!")
