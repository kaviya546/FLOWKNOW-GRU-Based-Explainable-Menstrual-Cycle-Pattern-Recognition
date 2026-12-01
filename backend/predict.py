import numpy as np

CLASS_NAMES = [
    "Regular",
    "Stress-associated",
    "PCOS-associated",
    "Thyroid-associated"
]

class DummyEncoder:
    classes_ = np.array(CLASS_NAMES)

    def inverse_transform(self, values):
        return [CLASS_NAMES[int(v)] for v in values]

label_encoder = DummyEncoder()


def predict_flowknow(
    cycle_length,
    period_duration,
    acne,
    fatigue,
    mood_changes,
    weight_changes,
    hair_changes,
    cramps,
    stress_level
):

    scores = np.array([0.10, 0.10, 0.10, 0.10])

    # Stress-associated pattern
    if stress_level >= 7 or mood_changes:
        scores[1] += 0.40

    # PCOS-associated pattern
    if acne and weight_changes and hair_changes:
        scores[2] += 0.60
    elif acne and hair_changes:
        scores[2] += 0.35

    # Thyroid-associated pattern
    if fatigue and weight_changes:
        scores[3] += 0.40

    if cycle_length > 35 or cycle_length < 21:
        scores[2] += 0.15
        scores[3] += 0.15

    if period_duration > 7:
        scores[3] += 0.10

    if cramps:
        scores[0] += 0.05

    scores = scores / scores.sum()

    predicted_index = np.argmax(scores)
    predicted_class = CLASS_NAMES[predicted_index]

    print("\n========== FLOWKNOW ==========")
    print("Predicted Pattern:", predicted_class)

    for name, probability in zip(CLASS_NAMES, scores):
        print(f"{name}: {probability * 100:.2f}%")

    print("\nResearch demonstration only.")
    print("Not a medical diagnosis.")
    print("=============================")

    return predicted_class, scores