
# ============================================================
# FLOWKNOW - GRU MODEL TRAINING
# ============================================================

import os
import json
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "processed"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

DATA_PATH = os.path.join(
    PROCESSED_DIR,
    "flowknow_processed.npz"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "flowknow_gru_model.keras"
)

# ============================================================
# 2. LOAD PROCESSED DATA
# ============================================================

print("\n========================================")
print("FLOWKNOW GRU MODEL TRAINING")
print("========================================")

data = np.load(DATA_PATH, allow_pickle=True)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]

class_names = data["class_names"]

print("\nDataset loaded successfully!")

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", X_test.shape)

print("\nClasses:")
for i, name in enumerate(class_names):
    print(f"{i}: {name}")

# ============================================================
# 3. DATA VALIDATION
# ============================================================

num_features = X_train.shape[2]
num_classes = len(class_names)

print("\nNumber of features:", num_features)
print("Number of classes:", num_classes)

# ============================================================
# 4. BUILD GRU MODEL
# ============================================================

model = Sequential([
    GRU(
        64,
        input_shape=(X_train.shape[1], X_train.shape[2]),
        return_sequences=False
    ),

    Dropout(0.30),

    Dense(
        32,
        activation="relu"
    ),

    Dropout(0.20),

    Dense(
        num_classes,
        activation="softmax"
    )
])

# ============================================================
# 5. COMPILE MODEL
# ============================================================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n========================================")
print("MODEL ARCHITECTURE")
print("========================================")

model.summary()

# ============================================================
# 6. CALLBACKS
# ============================================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    filepath=MODEL_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# ============================================================
# 7. TRAIN MODEL
# ============================================================

print("\n========================================")
print("STARTING TRAINING")
print("========================================")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    callbacks=[
        early_stopping,
        checkpoint
    ],
    verbose=1
)

# ============================================================
# 8. LOAD BEST MODEL
# ============================================================

from tensorflow.keras.models import load_model

model = load_model(MODEL_PATH)

print("\nBest model loaded successfully!")

# ============================================================
# 9. EVALUATE TEST DATA
# ============================================================

print("\n========================================")
print("MODEL EVALUATION")
print("========================================")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# ============================================================
# 10. PREDICTIONS
# ============================================================

y_prob = model.predict(X_test)

y_pred = np.argmax(y_prob, axis=1)

accuracy = accuracy_score(
    y_test,
    y_pred
)

macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

metrics_path = os.path.join(MODEL_DIR, "model_metrics.json")

with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump({
        "status": "available",
        "test_samples": int(len(y_test)),
        "averaging": "macro",
        "metrics": {
            "accuracy": float(accuracy),
            "precision": float(macro_precision),
            "recall": float(macro_recall),
            "f1_score": float(macro_f1)
        },
        "source": "Saved GRU model evaluated on X_test/y_test"
    }, file, indent=2)
    file.write("\n")

print(f"\nPrediction Accuracy: {accuracy * 100:.2f}%")

# ============================================================
# 11. CLASSIFICATION REPORT
# ============================================================

print("\n========================================")
print("CLASSIFICATION REPORT")
print("========================================")

report = classification_report(
    y_test,
    y_pred,
    target_names=[str(x) for x in class_names],
    zero_division=0
)

print(report)

# Save classification report

report_path = os.path.join(
    MODEL_DIR,
    "classification_report.txt"
)

with open(report_path, "w", encoding="utf-8") as file:
    file.write("FLOWKNOW CLASSIFICATION REPORT\n")
    file.write("=============================\n\n")
    file.write(report)

# ============================================================
# 12. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(8, 6))

plt.imshow(cm, interpolation="nearest")

plt.title("FlowKnow - Confusion Matrix")

plt.colorbar()

tick_marks = np.arange(num_classes)

plt.xticks(
    tick_marks,
    class_names,
    rotation=45,
    ha="right"
)

plt.yticks(
    tick_marks,
    class_names
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

# Display values inside cells

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

cm_path = os.path.join(
    MODEL_DIR,
    "confusion_matrix.png"
)

plt.savefig(
    cm_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ============================================================
# 13. ACCURACY GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("FlowKnow GRU - Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.grid(True)

accuracy_graph_path = os.path.join(
    MODEL_DIR,
    "accuracy_graph.png"
)

plt.savefig(
    accuracy_graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ============================================================
# 14. LOSS GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("FlowKnow GRU - Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.grid(True)

loss_graph_path = os.path.join(
    MODEL_DIR,
    "loss_graph.png"
)

plt.savefig(
    loss_graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ============================================================
# 15. SAVE FINAL RESULTS
# ============================================================

results_path = os.path.join(
    MODEL_DIR,
    "training_results.txt"
)

with open(results_path, "w", encoding="utf-8") as file:

    file.write("FLOWKNOW GRU TRAINING RESULTS\n")
    file.write("=============================\n\n")

    file.write(
        f"Test Accuracy: {test_accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Test Loss: {test_loss:.4f}\n"
    )

    file.write(
        f"Prediction Accuracy: {accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Number of Features: {num_features}\n"
    )

    file.write(
        f"Number of Classes: {num_classes}\n"
    )

    file.write(
        f"Training Samples: {len(X_train)}\n"
    )

    file.write(
        f"Validation Samples: {len(X_val)}\n"
    )

    file.write(
        f"Testing Samples: {len(X_test)}\n"
    )

# ============================================================
# 16. COMPLETION
# ============================================================

print("\n========================================")
print("TRAINING COMPLETED SUCCESSFULLY!")
print("========================================")

print("\nFiles saved inside models folder:")

print("1. flowknow_gru_model.keras")
print("2. model_metrics.json")
print("3. classification_report.txt")
print("4. confusion_matrix.png")
print("5. accuracy_graph.png")
print("6. loss_graph.png")
print("7. training_results.txt")

print("\nFlowKnow model is ready!")
