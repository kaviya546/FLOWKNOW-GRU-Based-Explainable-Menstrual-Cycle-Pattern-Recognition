
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("Loading FlowKnow dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. SEPARATE FEATURES AND TARGET
# --------------------------------------------------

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

X = df[feature_columns]
y = df[target_column]

print("\nFeatures separated successfully!")


# --------------------------------------------------
# 4. ENCODE TARGET LABELS
# --------------------------------------------------

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)

print("\nClass encoding:")

for index, class_name in enumerate(label_encoder.classes_):
    print(class_name, "=", index)


# --------------------------------------------------
# 5. SPLIT DATASET
# --------------------------------------------------

# 70% Training
# 15% Validation
# 15% Testing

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


# --------------------------------------------------
# 6. FEATURE SCALING
# --------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_val_scaled = scaler.transform(X_val)

X_test_scaled = scaler.transform(X_test)


print("\nFeature scaling completed!")


# --------------------------------------------------
# 7. RESHAPE DATA FOR GRU
# --------------------------------------------------

# GRU expects:
# (samples, timesteps, features)

TIMESTEPS = 1

X_train_gru = X_train_scaled.reshape(
    X_train_scaled.shape[0],
    TIMESTEPS,
    X_train_scaled.shape[1]
)

X_val_gru = X_val_scaled.reshape(
    X_val_scaled.shape[0],
    TIMESTEPS,
    X_val_scaled.shape[1]
)

X_test_gru = X_test_scaled.reshape(
    X_test_scaled.shape[0],
    TIMESTEPS,
    X_test_scaled.shape[1]
)


print("\nGRU reshaping completed!")

print("Training shape:", X_train_gru.shape)
print("Validation shape:", X_val_gru.shape)
print("Testing shape:", X_test_gru.shape)


# --------------------------------------------------
# 8. SAVE PREPROCESSING OBJECTS
# --------------------------------------------------

joblib.dump(
    scaler,
    os.path.join(OUTPUT_DIR, "scaler.pkl")
)

joblib.dump(
    label_encoder,
    os.path.join(OUTPUT_DIR, "label_encoder.pkl")
)


# --------------------------------------------------
# 9. SAVE PROCESSED DATA
# --------------------------------------------------

np.savez_compressed(
    os.path.join(OUTPUT_DIR, "flowknow_processed.npz"),

    X_train=X_train_gru,
    y_train=y_train,

    X_val=X_val_gru,
    y_val=y_val,

    X_test=X_test_gru,
    y_test=y_test,

    feature_columns=np.array(feature_columns),

    class_names=label_encoder.classes_
)


# --------------------------------------------------
# 10. FINAL OUTPUT
# --------------------------------------------------

print("\n====================================")
print("FLOWKNOW PREPROCESSING COMPLETED")
print("====================================")

print("Processed dataset saved at:")
print(OUTPUT_DIR)

print("\nFiles created:")
print("1. flowknow_processed.npz")
print("2. scaler.pkl")
print("3. label_encoder.pkl")

print("\nReady for GRU model training!")
