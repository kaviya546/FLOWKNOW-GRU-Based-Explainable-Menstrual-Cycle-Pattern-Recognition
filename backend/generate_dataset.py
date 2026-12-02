
import csv
import random
import os
import shutil

random.seed(42)

# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.abspath(
    os.path.join(
        BASE_DIR,
        "..",
        "dataset",
        "flowknow_dataset.csv"
    )
)

BACKUP_PATH = os.path.abspath(
    os.path.join(
        BASE_DIR,
        "..",
        "dataset",
        "flowknow_dataset_backup.csv"
    )
)

os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)

# ============================================================
# 2. FEATURES
# ============================================================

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

# ============================================================
# 3. RULE-BASED LABEL ASSIGNMENT
# These are synthetic demonstration rules, not medical criteria.
# ============================================================

def classify_pattern(row):

    cycle_length = row["cycle_length"]
    period_duration = row["period_duration"]
    acne = row["acne"]
    fatigue = row["fatigue"]
    mood_changes = row["mood_changes"]
    weight_changes = row["weight_changes"]
    hair_changes = row["hair_changes"]
    stress_level = row["stress_level"]

    # PCOS-associated synthetic pattern
    if (
        hair_changes == 1
        and acne == 1
        and (cycle_length < 26 or cycle_length > 35)
    ):
        return "PCOS-associated"

    # Thyroid-associated synthetic pattern
    elif (
        hair_changes == 1
        and acne == 0
        and fatigue == 1
        and weight_changes == 1
    ):
        return "Thyroid-associated"

    # Stress-associated synthetic pattern
    elif (
        stress_level == 2
        and hair_changes == 0
        and (fatigue == 1 or mood_changes == 1)
        and (cycle_length < 26 or cycle_length > 32)
    ):
        return "Stress-associated"

    # Regular synthetic pattern
    elif (
        26 <= cycle_length <= 32
        and 3 <= period_duration <= 7
        and hair_changes == 0
        and weight_changes == 0
        and stress_level <= 1
    ):
        return "Regular"

    return None


# ============================================================
# 4. GENERATE FEATURE PATTERNS
# ============================================================

def generate_features(target_class):

    if target_class == "Regular":

        return {
            "cycle_length": random.randint(26, 32),
            "period_duration": random.randint(3, 7),
            "acne": random.choice([0, 0, 0, 1]),
            "fatigue": random.choice([0, 0, 1]),
            "mood_changes": random.choice([0, 1]),
            "weight_changes": 0,
            "hair_changes": 0,
            "cramps": random.choice([0, 1]),
            "stress_level": random.choice([0, 1])
        }

    elif target_class == "Stress-associated":

        return {
            "cycle_length": random.choice([
                random.randint(20, 25),
                random.randint(33, 45)
            ]),
            "period_duration": random.randint(2, 8),
            "acne": random.choice([0, 1]),
            "fatigue": random.choice([1, 1, 0]),
            "mood_changes": random.choice([1, 1, 0]),
            "weight_changes": random.choice([0, 1]),
            "hair_changes": 0,
            "cramps": random.choice([0, 1]),
            "stress_level": 2
        }

    elif target_class == "PCOS-associated":

        return {
            "cycle_length": random.choice([
                random.randint(20, 25),
                random.randint(36, 60)
            ]),
            "period_duration": random.randint(2, 9),
            "acne": 1,
            "fatigue": random.choice([0, 1]),
            "mood_changes": random.choice([0, 1]),
            "weight_changes": random.choice([0, 1]),
            "hair_changes": 1,
            "cramps": random.choice([0, 1]),
            "stress_level": random.randint(0, 2)
        }

    else:  # Thyroid-associated

        return {
            "cycle_length": random.choice([
                random.randint(20, 25),
                random.randint(33, 50)
            ]),
            "period_duration": random.randint(2, 9),
            "acne": 0,
            "fatigue": 1,
            "mood_changes": random.choice([0, 1]),
            "weight_changes": 1,
            "hair_changes": 1,
            "cramps": random.choice([0, 1]),
            "stress_level": random.choice([0, 1])
        }


# ============================================================
# 5. CREATE DATASET
# ============================================================

print("\n========================================")
print("FLOWKNOW DATASET GENERATION")
print("========================================")

# Preserve the existing dataset before replacing it.
if os.path.exists(DATASET_PATH):

    if not os.path.exists(BACKUP_PATH):
        shutil.copy2(DATASET_PATH, BACKUP_PATH)
        print("\nExisting dataset backup created.")

    else:
        print("\nExisting backup already present.")

rows = []

seen_features = set()

records_per_class = 250

for target_class in classes:

    count = 0
    attempts = 0

    while count < records_per_class and attempts < 100000:

        attempts += 1

        features = generate_features(target_class)

        # Derive label from features, not from random selection.
        actual_class = classify_pattern(features)

        if actual_class != target_class:
            continue

        feature_key = tuple(features.values())

        # Prevent duplicate feature combinations.
        if feature_key in seen_features:
            continue

        seen_features.add(feature_key)

        row = [
            features["cycle_length"],
            features["period_duration"],
            features["acne"],
            features["fatigue"],
            features["mood_changes"],
            features["weight_changes"],
            features["hair_changes"],
            features["cramps"],
            features["stress_level"],
            actual_class
        ]

        rows.append(row)
        count += 1

    if count != records_per_class:
        raise RuntimeError(
            f"Could not generate enough unique records for {target_class}. "
            f"Generated: {count}"
        )

# Shuffle dataset
random.shuffle(rows)

# ============================================================
# 6. SAVE DATASET
# ============================================================

with open(
    DATASET_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)
    writer.writerow(columns)
    writer.writerows(rows)

# ============================================================
# 7. DISPLAY RESULTS
# ============================================================

print("\nDataset generated successfully!")

print("Total records:", len(rows))
print("Saved location:", DATASET_PATH)

print("\nClass distribution:")

for class_name in classes:

    count = sum(
        1 for row in rows
        if row[-1] == class_name
    )

    print(f"{class_name}: {count}")

print("\nUnique feature combinations:", len(seen_features))

print("\n========================================")
print("DATASET GENERATION COMPLETED")
print("========================================")

print("\nNote: This is synthetic demonstration data.")
print("These labels are not medical diagnoses.")
