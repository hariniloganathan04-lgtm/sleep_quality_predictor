import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier

# -----------------------------
# 1. Sample Dataset
# -----------------------------
data = {
    "sleep_duration": [8, 6, 5, 7, 4, 9, 6, 5],
    "exercise": [40, 15, 0, 30, 0, 60, 20, 5],
    "screen_time": [30, 90, 120, 45, 180, 20, 100, 150],
    "caffeine": [0, 2, 3, 1, 4, 0, 2, 3],
    "stress": [2, 6, 8, 4, 9, 1, 5, 7],
    "mood": [0, 1, 2, 0, 3, 0, 1, 2],
    "interruptions": [0, 1, 1, 0, 1, 0, 0, 1],
    "sleep_quality": ["Good", "Average", "Poor", "Good", "Poor", "Good", "Average", "Poor"]
}

df = pd.DataFrame(data)

X = df.drop("sleep_quality", axis=1)
y = df["sleep_quality"]

# -----------------------------
# 2. Train Model
# -----------------------------
model = DecisionTreeClassifier()
model.fit(X, y)

# -----------------------------
# 3. User Inputs
# -----------------------------
print("\n--- Sleep Quality Predictor ---\n")

sleep_duration = float(input("Sleep Duration (hours): "))

bedtime = input("Bedtime (HH:MM): ")
wake_time = input("Wake-up Time (HH:MM): ")

exercise = int(input("Exercise Duration (minutes): "))
screen_time = int(input("Screen Time Before Bed (minutes): "))

print("\nCaffeine Intake:")
print("0 - None | 1 - Low | 2 - Moderate | 3 - High")
caffeine = int(input("Enter choice: "))

stress = int(input("Stress Level (0 to 10): "))

print("\nMood Before Sleep:")
print("0 - Happy | 1 - Neutral | 2 - Sad | 3 - Anxious")
mood = int(input("Enter mood: "))

interruptions = int(input("Sleep Interruptions (0-No, 1-Yes): "))

# -----------------------------
# 4. Prediction
# -----------------------------
user_data = np.array([[sleep_duration, exercise, screen_time,
                       caffeine, stress, mood, interruptions]])

prediction = model.predict(user_data)

print("\nPredicted Sleep Quality:", prediction[0])

# -----------------------------
# 5. Suggestions
# -----------------------------
print("\nPersonalized Tips:")

if screen_time > 60:
    print("- Reduce screen time before bed.")
if caffeine >= 2:
    print("- Avoid caffeine in the evening.")
if exercise < 20:
    print("- Increase daily physical activity.")
if stress > 6:
    print("- Practice relaxation or meditation.")
if interruptions == 1:
    print("- Maintain a calm sleep environment.")
if sleep_duration < 6:
    print("- Aim for at least 7–8 hours of sleep.")

print("\nThank you for using Sleep Quality Predictor!")
