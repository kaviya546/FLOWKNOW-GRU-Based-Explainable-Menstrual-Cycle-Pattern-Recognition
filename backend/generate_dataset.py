
import csv
import random
import os

random.seed(42)

# Dataset location
dataset_path = os.path.join(
    os.path.dirname(__file__),
    "..",
    "dataset",
    "flowknow_dataset.csv"
)

dataset_path = os.path.abspath(dataset_path)

# Feature columns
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

# Demo data patterns (synthetic, for software testing only)
classes = [
    "Regular",
    "Stress-associated",
    "PCOS-associated",
    "Thyroid-associated"
]

rows = []

for _ in range(1000):

    classification = random.choice(classes)

    if classification == "Regular":

        cycle_length = random.randint(26, 32)
        period_duration = random.randint(3, 7)
        acne = random.choice([0, 0, 0, 1])
        fatigue = random.choice([0, 0, 1])
        mood_changes = random.choice([0, 1])
        weight_changes = 0
        hair_changes = 0
        cramps = random.choice([0, 1])
        stress_level = random.choice([0, 1])

    elif classification == "Stress-associated":

        cycle_length = random.choice([
            random.randint(20, 25),
            random.randint(33, 45)
        ])
        period_duration = random.randint(2, 8)
        acne = random.choice([0, 1])
        fatigue = random.choice([1, 1, 0])
        mood_changes = random.choice([1, 1, 0])
        weight_changes = random.choice([0, 0, 1])
        hair_changes = 0
        cramps = random.choice([0, 1])
        stress_level = random.choice([1, 2, 2])

    elif classification == "PCOS-associated":

        cycle_length = random.choice([
            random.randint(20, 25),
            random.randint(36, 60)
        ])
        period_duration = random.randint(2, 9)
        acne = random.choice([1, 1, 1, 0])
        fatigue = random.choice([0, 1])
        mood_changes = random.choice([0, 1])
        weight_changes = random.choice([1, 1, 0])
        hair_changes = random.choice([1, 1, 0])
        cramps = random.choice([0, 1])
        stress_level = random.choice([0, 1, 2])

    else:  # Thyroid-associated demo class

        cycle_length = random.choice([
            random.randint(20, 25),
            random.randint(33, 50)
        ])
        period_duration = random.randint(2, 9)
        acne = random.choice([0, 1])
        fatigue = random.choice([1, 1, 1, 0])
        mood_changes = random.choice([1, 0])
        weight_changes = random.choice([1, 1, 1, 0])
        hair_changes = random.choice([1, 1, 0])
        cramps = random.choice([0, 1])
        stress_level = random.choice([0, 1, 2])

    row = [
        cycle_length,
        period_duration,
        acne,
        fatigue,
        mood_changes,
        weight_changes,
        hair_changes,
        cramps,
        stress_level,
        classification
    ]

    rows.append(row)


# Create dataset folder if it doesn't exist
os.makedirs(os.path.dirname(dataset_path), exist_ok=True)

# Write dataset to CSV
with open(dataset_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow(columns)
    writer.writerows(rows)


print("Dataset generated successfully!")
print("Total records:", len(rows))
print("Saved location:", dataset_path)

print("\nClass distribution:")

for class_name in classes:

    count = sum(
        1 for row in rows
        if row[-1] == class_name
    )

    print(class_name, ":", count)
