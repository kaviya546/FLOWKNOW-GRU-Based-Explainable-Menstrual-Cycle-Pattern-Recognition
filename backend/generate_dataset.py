
import csv
import random
import os
import shutil

random.seed(42)

# 1. PATHS
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.abspath(
    os.path.join(BASE_DIR, "..", "dataset", "flowknow_dataset.csv")
)

BACKUP_PATH = os.path.abspath(
    os.path.join(BASE_DIR, "..", "dataset", "flowknow_dataset_backup.csv")
)

os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)

# 2. FEATURES AND CLASSES
columns = [
    "cycle_length",
    "period_duration",
    "acne",
    "fatigue",
    "mood_changes",
    "weight_changes",
    "hair_changes",
    "cramps",
    "stress_level",
    "classification"
]

classes = [
    "Regular",
    "Stress-associated",
    "PCOS-associated",
    "Thyroid-associated"
]

RECORDS_PER_CLASS = 250


# 3. GENERATE SYNTHETIC FEATURES
# These distributions and labels are synthetic software demonstrations only.
# A label is assigned from the sampling category, not clinical assessment.

def generate_features(target_class):

    if target_class == "Regular":
        return [
            random.randint(27, 33),
            random.randint(3, 6),
            random.choice([0, 0, 0, 1]),
            random.choice([0, 0, 1]),
            random.choice([0, 0, 1]),
            random.choice([0, 0, 0, 1]),
            random.choice([0, 0, 0, 1]),
            random.choice([0, 1]),
            random.randint(0, 3)
        ]

    elif target_class == "Stress-associated":
        return [
            random.randint(23, 40),
            random.randint(2, 8),
            random.choice([0, 1]),
            random.choice([0, 1, 1]),
            random.choice([0, 1, 1]),
            random.choice([0, 1]),
            random.choice([0, 1]),
            random.choice([0, 1]),
            random.randint(6, 10)
        ]

    elif target_class == "PCOS-associated":
        return [
            random.randint(35, 50),
            random.randint(3, 9),
            random.choice([1, 1, 1, 0]),
            random.choice([0, 1]),
            random.choice([0, 1]),
            random.choice([1, 1, 1, 0]),
            random.choice([1, 1, 1, 0]),
            random.choice([0, 1]),
            random.randint(1, 6)
        ]

    else:  # Thyroid-associated
        return [
            random.randint(20, 45),
            random.randint(2, 9),
            random.choice([0, 0, 1]),
            random.choice([1, 1, 1, 0]),
            random.choice([0, 1]),
            random.choice([1, 1, 0]),
            random.choice([1, 1, 0]),
            random.choice([0, 1]),
            random.randint(1, 6)
        ]


# 4. BACKUP EXISTING DATASET
print("\nFLOWKNOW DATASET GENERATION")

if os.path.exists(DATASET_PATH) and not os.path.exists(BACKUP_PATH):
    shutil.copy2(DATASET_PATH, BACKUP_PATH)
    print("Backup created successfully.")

# 5. GENERATE RECORDS
rows = []
seen_features = set()

for class_name in classes:
    generated = 0
    attempts = 0
    while generated < RECORDS_PER_CLASS:
        attempts += 1
        if attempts > RECORDS_PER_CLASS * 100:
            raise RuntimeError(
                f"Could not generate enough unique feature rows for {class_name}."
            )
        features = generate_features(class_name)
        feature_key = tuple(features)
        if feature_key in seen_features:
            continue
        seen_features.add(feature_key)
        rows.append(features + [class_name])
        generated += 1

random.shuffle(rows)

# 6. SAVE CSV
with open(DATASET_PATH, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(columns)
    writer.writerows(rows)

# 7. DISPLAY RESULTS
print("\nDataset generated successfully!")
print("Total records:", len(rows))
print("Unique feature records:", len(seen_features))
print("Saved at:", DATASET_PATH)

print("\nClass distribution:")

for class_name in classes:
    count = sum(1 for row in rows if row[-1] == class_name)
    print(f"{class_name}: {count}")

print("\nRemember: These are synthetic research labels,")
print("not medical diagnoses.")
