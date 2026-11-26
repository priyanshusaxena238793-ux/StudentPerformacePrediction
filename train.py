import pandas as pd
import numpy as np
import joblib
import time
import json

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data/student_performance_cleaned.csv"

MODELS_DIR = BASE_DIR / "models"

MODELS_DIR.mkdir(exist_ok=True)

# =====================================
# 2. LOAD CLEANED DATASET
# =====================================

df = pd.read_csv(DATA_PATH)

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# =====================================
# 3. FEATURE SELECTION
# =====================================

numerical_features = [
    "Age",
    "AttendanceRate",
    "StudyHoursPerWeek",
    "SleepHoursPerDay",
    "PreviousGrade",
    "ExtracurricularActivities"
]

categorical_features = [
    "Gender",
    "ParentalSupport",
    "OnlineClassesTaken"
]

features = numerical_features + categorical_features

X = df[features]

y = df["FinalGrade"]

print("\nIndependent Features:")
print(X.columns.tolist())

print("\nTarget Variable: FinalGrade")

print("Input Shape:", X.shape)
print("Target Shape:", y.shape)

# =====================================
# 4. SPLIT DATASET
# =====================================

X_train, X_remaining, y_train, y_remaining = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_remaining,
    y_remaining,
    test_size=2/3,
    random_state=42
)

print("\n========== DATASET SPLIT ==========")

print("Training Records:", len(X_train))
print("Validation Records:", len(X_val))
print("Testing Records:", len(X_test))

# =====================================
# 5. DATA PREPROCESSING
# =====================================

def create_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                numerical_features
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                categorical_features
            )
        ]
    )

# =====================================
# 6. DEFINE ML MODELS
# =====================================

models = {

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.1,
        random_state=42
    )
}

# =====================================
# 7. TRAIN AND COMPARE MODELS
# =====================================

results = []

trained_models = {}

for name, model in models.items():

    print("\n====================================")
    print("Training Model:", name)
    print("====================================")

    start_time = time.time()

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", model)
    ])

    # Train the model
    pipeline.fit(X_train, y_train)

    # Validation predictions
    y_pred = pipeline.predict(X_val)

    y_pred = np.clip(y_pred, 0, 100)

    # Evaluation metrics
    mae = mean_absolute_error(y_val, y_pred)

    mse = mean_squared_error(y_val, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_val, y_pred)

    training_time = time.time() - start_time

    print("MAE:", round(mae, 4))
    print("MSE:", round(mse, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    print(
        "Elapsed Time:",
        round(training_time, 2),
        "seconds"
    )

    results.append({
        "Model": name,
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R2 Score": float(r2),
        "Elapsed Time": float(training_time)
    })

    trained_models[name] = pipeline

    # Save individual trained model
    filename = name.lower().replace(" ", "_")

    joblib.dump(
        pipeline,
        MODELS_DIR / f"{filename}.pkl"
    )

# =====================================
# 8. MODEL COMPARISON
# =====================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSE",
    ascending=True
)

print("\n========== MODEL COMPARISON ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    MODELS_DIR / "model_comparison.csv",
    index=False
)

# =====================================
# 9. SELECT BEST MODEL
# =====================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)

# Save best model
joblib.dump(
    best_model,
    MODELS_DIR / "best_model.pkl"
)

# =====================================
# 10. FINAL TEST EVALUATION
# =====================================

test_predictions = best_model.predict(X_test)

test_predictions = np.clip(
    test_predictions,
    0,
    100
)

test_mae = mean_absolute_error(
    y_test,
    test_predictions
)

test_mse = mean_squared_error(
    y_test,
    test_predictions
)

test_rmse = np.sqrt(test_mse)

test_r2 = r2_score(
    y_test,
    test_predictions
)

print("\n========== FINAL TEST RESULTS ==========")

print("Selected Model:", best_model_name)
print("Test MAE:", round(test_mae, 4))
print("Test MSE:", round(test_mse, 4))
print("Test RMSE:", round(test_rmse, 4))
print("Test R2 Score:", round(test_r2, 4))

# =====================================
# 11. SAVE ACTUAL VS PREDICTED VALUES
# =====================================

prediction_df = pd.DataFrame({
    "Actual Marks": y_test.to_numpy(),
    "Predicted Marks": test_predictions
})

prediction_df["Absolute Error"] = abs(
    prediction_df["Actual Marks"] -
    prediction_df["Predicted Marks"]
)

prediction_df.to_csv(
    MODELS_DIR / "test_predictions.csv",
    index=False
)

# =====================================
# 12. SAVE EVALUATION METRICS
# =====================================

metrics = {
    "Best Model": best_model_name,
    "Total Records": len(df),
    "Training Records": len(X_train),
    "Validation Records": len(X_val),
    "Testing Records": len(X_test),
    "MAE": float(test_mae),
    "MSE": float(test_mse),
    "RMSE": float(test_rmse),
    "R2 Score": float(test_r2)
}

with open(
    MODELS_DIR / "metrics.json",
    "w"
) as file:

    json.dump(metrics, file, indent=4)

print("\n====================================")
print("All Models Trained Successfully!")
print("Best Model Saved Successfully!")
print("Evaluation Results Saved!")
print("====================================")