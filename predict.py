import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models/best_model.pkl"

DATA_PATH = (
    BASE_DIR / "data/student_performance_cleaned.csv"
)

METRICS_PATH = BASE_DIR / "models/metrics.json"

# =====================================
# 2. LOAD TRAINED MODEL
# =====================================

model = joblib.load(MODEL_PATH)

df = pd.read_csv(DATA_PATH)

with open(METRICS_PATH) as file:
    metrics = json.load(file)

# =====================================
# 3. FEATURE COLUMNS
# =====================================

FEATURES = [
    "Age",
    "AttendanceRate",
    "StudyHoursPerWeek",
    "SleepHoursPerDay",
    "PreviousGrade",
    "ExtracurricularActivities",
    "Gender",
    "ParentalSupport",
    "OnlineClassesTaken"
]

# =====================================
# 4. GRADE CALCULATION
# =====================================

def calculate_grade(marks):

    if marks >= 90:
        return "A"

    elif marks >= 80:
        return "B"

    elif marks >= 70:
        return "C"

    elif marks >= 60:
        return "D"

    elif marks >= 50:
        return "E"

    else:
        return "F"

# =====================================
# 5. PASS / FAIL CALCULATION
# =====================================

def calculate_result(marks):

    if marks >= 60:
        return "Pass"

    return "Fail"

# =====================================
# 6. VERIFY GRADING RULES
# =====================================

if not df["FinalGrade"].map(
    calculate_grade
).eq(df["Grade"]).all():

    raise ValueError(
        "Grade thresholds do not match dataset."
    )

# =====================================
# 7. STUDENT PERFORMANCE PREDICTION
# =====================================

def predict_performance(
    age,
    attendance,
    study_hours,
    sleep_hours,
    previous_grade,
    extracurricular,
    gender,
    parental_support,
    online_classes
):

    # Create student input
    student_data = pd.DataFrame([{
        "Age": age,
        "AttendanceRate": attendance,
        "StudyHoursPerWeek": study_hours,
        "SleepHoursPerDay": sleep_hours,
        "PreviousGrade": previous_grade,
        "ExtracurricularActivities": extracurricular,
        "Gender": gender,
        "ParentalSupport": parental_support,
        "OnlineClassesTaken": online_classes
    }])

    student_data = student_data[FEATURES]

    # Validate categorical inputs
    for col in [
        "Gender",
        "ParentalSupport",
        "OnlineClassesTaken"
    ]:

        if student_data[col].iloc[0] not in df[col].unique():

            raise ValueError(
                f"Invalid category for {col}"
            )

    # Validate and cap numerical inputs
    for col in FEATURES:

        if col in [
            "Gender",
            "ParentalSupport",
            "OnlineClassesTaken"
        ]:
            continue

        value = student_data[col].iloc[0]

        if not np.isfinite(value):
            raise ValueError(f"Invalid value for {col}")

        student_data[col] = student_data[col].clip(
            lower=df[col].min(),
            upper=df[col].max()
        )

    # Generate prediction
    prediction = model.predict(student_data)[0]

    prediction = float(
        np.clip(prediction, 0, 100)
    )

    predicted_marks = round(prediction, 2)

    # Calculate grade and result
    grade = calculate_grade(predicted_marks)

    result = calculate_result(predicted_marks)

    # Return prediction details
    return {
        "Predicted Marks": predicted_marks,
        "Grade": grade,
        "Result": result,
        "Model": metrics["Best Model"]
    }

# =====================================
# 8. STUDY SUGGESTIONS
# =====================================

def get_suggestions(
    attendance,
    study_hours,
    sleep_hours,
    previous_grade
):

    suggestions = []

    if attendance < 75:

        suggestions.append(
            "Improve classroom attendance."
        )

    if study_hours < 15:

        suggestions.append(
            "Consider increasing weekly study time."
        )

    if sleep_hours < 7:

        suggestions.append(
            "Maintain a healthy sleep routine."
        )

    if previous_grade < 60:

        suggestions.append(
            "Revise difficult subjects and previous topics."
        )

    if not suggestions:

        suggestions.append(
            "Maintain consistent academic habits."
        )

    return suggestions

# =====================================
# 9. TEST PREDICTION
# =====================================

if __name__ == "__main__":

    print("Model Loaded Successfully!")

    print(
        "Selected Model:",
        metrics["Best Model"]
    )

    print("\n========== SAMPLE INPUT ==========")

    sample = {
        "age": 20,
        "attendance": 85,
        "study_hours": 20,
        "sleep_hours": 7,
        "previous_grade": 75,
        "extracurricular": 2,
        "gender": df["Gender"].mode().iloc[0],
        "parental_support": df["ParentalSupport"].mode().iloc[0],
        "online_classes": df["OnlineClassesTaken"].mode().iloc[0]
    }

    for key, value in sample.items():

        print(key, ":", value)

    prediction = predict_performance(**sample)

    print("\n========== PREDICTION RESULT ==========")

    for key, value in prediction.items():

        print(key, ":", value)

    print("\n========== SUGGESTIONS ==========")

    suggestions = get_suggestions(
        attendance=85,
        study_hours=20,
        sleep_hours=7,
        previous_grade=75
    )

    for suggestion in suggestions:

        print("-", suggestion)

    print("\nPrediction Completed Successfully!")