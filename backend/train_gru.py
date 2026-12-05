
# ============================================================
# FLOWKNOW - GRU MODEL TRAINING AND CONFIGURATION COMPARISON
# ============================================================

import os
import json
import random
import shutil
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, GRU, Dense, Dropout
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ============================================================
# 2. PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROCESSED_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
TUNING_DIR = os.path.join(MODEL_DIR, "gru_tuning")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(TUNING_DIR, exist_ok=True)

DATA_PATH = os.path.join(
    PROCESSED_DIR, "flowknow_processed.npz"
)

MODEL_PATH = os.path.join(
    MODEL_DIR, "flowknow_gru_model.keras"
)

METRICS_PATH = os.path.join(
    MODEL_DIR, "model_metrics.json"
)

# ============================================================
# 3. LOAD PROCESSED DATA
# ============================================================

print("\n========================================")
print("FLOWKNOW GRU MODEL TRAINING")
print("========================================")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        "Processed dataset not found. "
        "Run preprocess_data.py first."
    )

data = np.load(DATA_PATH, allow_pickle=True)

X_train = data["X_train"].astype("float32")
y_train = data["y_train"].astype("int32")

X_val = data["X_val"].astype("float32")
y_val = data["y_val"].astype("int32")

X_test = data["X_test"].astype("float32")
y_test = data["y_test"].astype("int32")

class_names = [str(x) for x in data["class_names"]]

num_features = X_train.shape[2]
num_classes = len(class_names)

print("\nDataset loaded successfully!")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)
print("Classes:", class_names)

# ============================================================
# 4. VALIDATE DATA
# ============================================================

if X_train.ndim != 3:
    raise ValueError("Input data must have 3 dimensions.")

if X_train.shape[1] != 1:
    raise ValueError("Unexpected timestep dimension.")

if len(np.unique(y_train)) != num_classes:
    raise ValueError("Training data does not contain all classes.")

if not all(
    np.isfinite(arr).all()
    for arr in [X_train, X_val, X_test]
):
    raise ValueError("Dataset contains invalid values.")

# ============================================================
# 5. GRU CONFIGURATIONS
# ============================================================

CONFIGURATIONS = [
    {
        "name": "GRU_32",
        "units": 32,
        "dense_units": 16,
        "dropout": 0.30,
        "l2_value": 0.001,
        "learning_rate": 0.001
    },
    {
        "name": "GRU_48",
        "units": 48,
        "dense_units": 24,
        "dropout": 0.35,
        "l2_value": 0.001,
        "learning_rate": 0.0007
    },
    {
        "name": "GRU_64",
        "units": 64,
        "dense_units": 32,
        "dropout": 0.40,
        "l2_value": 0.001,
        "learning_rate": 0.0005
    }
]

# ============================================================
# 6. MODEL BUILDER
# ============================================================

def build_gru_model(config):

    model = Sequential([
        Input(shape=(X_train.shape[1], num_features)),

        GRU(
            config["units"],
            return_sequences=False
        ),

        Dropout(config["dropout"]),

        Dense(
            config["dense_units"],
            activation="relu",
            kernel_regularizer=l2(config["l2_value"])
        ),

        Dropout(config["dropout"] / 2),

        Dense(
            num_classes,
            activation="softmax"
        )
    ])

    model.compile(
        optimizer=Adam(
            learning_rate=config["learning_rate"]
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

# ============================================================
# 7. TRAIN AND COMPARE CONFIGURATIONS
# ============================================================

comparison_results = []
best_config = None
best_val_accuracy = -1
best_val_loss = float("inf")
best_model_path = None
best_history = None

for config in CONFIGURATIONS:

    print("\n========================================")
    print("Training configuration:", config["name"])
    print("========================================")

    tf.keras.backend.clear_session()

    model = build_gru_model(config)

    checkpoint_path = os.path.join(
        TUNING_DIR,
        config["name"] + ".keras"
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=1
    )

    checkpoint = ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=0
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=0.00001,
        verbose=1
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=16,
        callbacks=[
            early_stopping,
            checkpoint,
            reduce_lr
        ],
        shuffle=True,
        verbose=1
    )

    best_candidate = load_model(checkpoint_path)

    val_loss, val_accuracy = best_candidate.evaluate(
        X_val,
        y_val,
        verbose=0
    )

    print("\nConfiguration:", config["name"])
    print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")

    comparison_results.append({
        "configuration": config["name"],
        "validation_accuracy": float(val_accuracy),
        "validation_loss": float(val_loss)
    })

    # Select using validation results only.
    if (
        val_accuracy > best_val_accuracy
        or (
            np.isclose(val_accuracy, best_val_accuracy)
            and val_loss < best_val_loss
        )
    ):
        best_val_accuracy = val_accuracy
        best_val_loss = val_loss
        best_config = config
        best_model_path = checkpoint_path
        best_history = history

# ============================================================
# 8. SELECT BEST MODEL
# ============================================================

if best_model_path is None:
    raise RuntimeError("No trained GRU model was selected.")

print("\n========================================")
print("BEST GRU CONFIGURATION")
print("========================================")

print("Selected:", best_config["name"])
print(f"Validation Accuracy: {best_val_accuracy * 100:.2f}%")
print(f"Validation Loss: {best_val_loss:.4f}")

# Copy the selected checkpoint to the main model path.
shutil.copy2(best_model_path, MODEL_PATH)

model = load_model(MODEL_PATH)

# ============================================================
# 9. FINAL TEST EVALUATION
# ============================================================

print("\n========================================")
print("FINAL TEST DATA EVALUATION")
print("========================================")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

y_prob = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

accuracy = accuracy_score(y_test, y_pred)

macro_precision, macro_recall, macro_f1, _ = (
    precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=np.arange(num_classes),
        average="macro",
        zero_division=0
    )
)

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")
print(f"Macro Precision: {macro_precision * 100:.2f}%")
print(f"Macro Recall: {macro_recall * 100:.2f}%")
print(f"Macro F1 Score: {macro_f1 * 100:.2f}%")

# ============================================================
# 10. SAVE METRICS
# ============================================================

metrics = {
    "status": "available",
    "selected_configuration": best_config,
    "validation_accuracy": float(best_val_accuracy),
    "validation_loss": float(best_val_loss),
    "test_samples": int(len(y_test)),
    "split_samples": {
        "training": int(len(y_train)),
        "validation": int(len(y_val)),
        "testing": int(len(y_test)),
    },
    "feature_order": [str(name) for name in data["feature_columns"]],
    "class_names": class_names,
    "data_type": "synthetic research/demo data; not clinically validated",
    "timesteps": int(X_train.shape[1]),
    "averaging": "macro",
    "metrics": {
        "accuracy": float(accuracy),
        "precision": float(macro_precision),
        "recall": float(macro_recall),
        "f1_score": float(macro_f1),
        "test_loss": float(test_loss)
    },
    "configuration_comparison": comparison_results,
    "source": "GRU evaluated on held-out test dataset"
}

with open(METRICS_PATH, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

# ============================================================
# 11. CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_test,
    y_pred,
    labels=np.arange(num_classes),
    target_names=class_names,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

with open(
    os.path.join(MODEL_DIR, "classification_report.txt"),
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

# ============================================================
# 12. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(num_classes)
)

plt.figure(figsize=(8, 6))
plt.imshow(cm, interpolation="nearest")
plt.title("FlowKnow - Confusion Matrix")
plt.colorbar()

tick_marks = np.arange(num_classes)

plt.xticks(tick_marks, class_names, rotation=45, ha="right")
plt.yticks(tick_marks, class_names)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    os.path.join(MODEL_DIR, "confusion_matrix.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 13. ACCURACY GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    best_history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    best_history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("FlowKnow GRU - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(MODEL_DIR, "accuracy_graph.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

for metric_name, display_name, filename in [
    ("accuracy", "Training Accuracy", "training_accuracy_graph.png"),
    ("val_accuracy", "Validation Accuracy", "validation_accuracy_graph.png"),
]:
    plt.figure(figsize=(8, 5))
    plt.plot(best_history.history[metric_name], label=display_name)
    plt.title(f"FlowKnow GRU - {display_name}")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(MODEL_DIR, filename), dpi=300, bbox_inches="tight")
    plt.close()

# ============================================================
# 14. LOSS GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    best_history.history["loss"],
    label="Training Loss"
)

plt.plot(
    best_history.history["val_loss"],
    label="Validation Loss"
)

plt.title("FlowKnow GRU - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(MODEL_DIR, "loss_graph.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

for metric_name, display_name, filename in [
    ("loss", "Training Loss", "training_loss_graph.png"),
    ("val_loss", "Validation Loss", "validation_loss_graph.png"),
]:
    plt.figure(figsize=(8, 5))
    plt.plot(best_history.history[metric_name], label=display_name)
    plt.title(f"FlowKnow GRU - {display_name}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(MODEL_DIR, filename), dpi=300, bbox_inches="tight")
    plt.close()

# ============================================================
# 15. SAVE TRAINING RESULTS
# ============================================================

results_path = os.path.join(
    MODEL_DIR,
    "training_results.txt"
)

with open(results_path, "w", encoding="utf-8") as file:

    file.write("FLOWKNOW GRU TRAINING RESULTS\n")
    file.write("==============================\n\n")

    file.write(f"Selected Configuration: {best_config['name']}\n")
    file.write(f"Validation Accuracy: {best_val_accuracy * 100:.2f}%\n")
    file.write(f"Test Accuracy: {accuracy * 100:.2f}%\n")
    file.write(f"Test Loss: {test_loss:.4f}\n")
    file.write(f"Macro Precision: {macro_precision * 100:.2f}%\n")
    file.write(f"Macro Recall: {macro_recall * 100:.2f}%\n")
    file.write(f"Macro F1 Score: {macro_f1 * 100:.2f}%\n\n")
    file.write("Data note: Synthetic research/demo data; not clinically validated.\n")
    file.write("Input note: One timestep per example; no multi-cycle sequence.\n\n")

    file.write("CONFIGURATION COMPARISON\n")

    for result in comparison_results:
        file.write(
            f"{result['configuration']}: "
            f"Validation Accuracy = "
            f"{result['validation_accuracy'] * 100:.2f}%, "
            f"Validation Loss = "
            f"{result['validation_loss']:.4f}\n"
        )

    file.write(f"\nNumber of Features: {num_features}\n")
    file.write(f"Number of Classes: {num_classes}\n")
    file.write(f"Training Samples: {len(X_train)}\n")
    file.write(f"Validation Samples: {len(X_val)}\n")
    file.write(f"Testing Samples: {len(X_test)}\n")

# ============================================================
# 16. COMPLETION
# ============================================================

print("\n========================================")
print("FLOWKNOW TRAINING COMPLETED")
print("========================================")

print(f"Selected GRU: {best_config['name']}")
print(f"Validation Accuracy: {best_val_accuracy * 100:.2f}%")
print(f"Final Test Accuracy: {accuracy * 100:.2f}%")
print(f"Final Precision: {macro_precision * 100:.2f}%")
print(f"Final Recall: {macro_recall * 100:.2f}%")
print(f"Final F1 Score: {macro_f1 * 100:.2f}%")

print("\nFiles saved inside models folder:")
print("1. flowknow_gru_model.keras")
print("2. model_metrics.json")
print("3. classification_report.txt")
print("4. confusion_matrix.png")
print("5. accuracy_graph.png")
print("6. loss_graph.png")
print("7. training_accuracy_graph.png")
print("8. validation_accuracy_graph.png")
print("9. training_loss_graph.png")
print("10. validation_loss_graph.png")
print("7. training_results.txt")
print("8. gru_tuning folder")

print("\nFlowKnow GRU training finished!")
