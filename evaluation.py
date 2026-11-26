import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json

from pathlib import Path

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# 1. Project paths
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

ASSETS_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# 2. Load model results
comparison = pd.read_csv(
    MODELS_DIR / "model_comparison.csv"
)

predictions = pd.read_csv(
    MODELS_DIR / "test_predictions.csv"
)

with open(MODELS_DIR / "metrics.json") as file:
    metrics = json.load(file)

print("Model Results Loaded Successfully!")

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

print("\n========== FINAL TEST METRICS ==========")

for key, value in metrics.items():
    print(key, ":", value)

# 3. Model comparison graphs
graph_metrics = {
    "R2 Score": "model_r2_comparison.png",
    "RMSE": "model_rmse_comparison.png",
    "MAE": "model_mae_comparison.png",
    "MSE": "model_mse_comparison.png"
}

for metric, filename in graph_metrics.items():

    plt.figure(figsize=(9, 6))

    sns.barplot(
        data=comparison,
        x="Model",
        y=metric
    )

    plt.title(f"Model Comparison - {metric}")
    plt.tight_layout()

    plt.savefig(
        ASSETS_DIR / filename,
        dpi=300
    )

    plt.close()

# 4. Actual vs predicted marks
plt.figure(figsize=(9, 7))

plt.scatter(
    predictions["Actual Marks"],
    predictions["Predicted Marks"],
    alpha=0.25,
    s=10
)

plt.plot(
    [0, 100],
    [0, 100],
    "r--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted Student Marks")
plt.legend()
plt.tight_layout()

plt.savefig(
    ASSETS_DIR / "actual_vs_predicted.png",
    dpi=300
)

plt.close()

# 5. Residual analysis
predictions["Residual"] = (
    predictions["Actual Marks"] -
    predictions["Predicted Marks"]
)

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=predictions,
    x="Predicted Marks",
    y="Residual",
    alpha=0.25
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.title("Residual Analysis")
plt.tight_layout()

plt.savefig(
    ASSETS_DIR / "residual_analysis.png",
    dpi=300
)

plt.close()

# 6. Error distribution
plt.figure(figsize=(9, 6))

sns.histplot(
    predictions["Residual"],
    bins=40,
    kde=True
)

plt.title("Prediction Error Distribution")
plt.xlabel("Residual")
plt.tight_layout()

plt.savefig(
    ASSETS_DIR / "error_distribution.png",
    dpi=300
)

plt.close()

# 7. Actual vs predicted line graph
sample = predictions.head(50)

plt.figure(figsize=(14, 6))

plt.plot(
    sample["Actual Marks"].to_numpy(),
    label="Actual Marks",
    marker="o"
)

plt.plot(
    sample["Predicted Marks"].to_numpy(),
    label="Predicted Marks",
    marker="x"
)

plt.title("Actual vs Predicted Marks - 50 Students")
plt.xlabel("Student Sample")
plt.ylabel("Marks")
plt.legend()
plt.tight_layout()

plt.savefig(
    ASSETS_DIR / "prediction_line_graph.png",
    dpi=300
)

plt.close()

# 8. Verify pass/fail threshold
df = pd.read_csv(
    BASE_DIR / "data/student_performance_cleaned.csv"
)

PASS_THRESHOLD = 60

expected_result = np.where(
    df["FinalGrade"] >= PASS_THRESHOLD,
    "Pass",
    "Fail"
)

if not np.array_equal(
    expected_result,
    df["Result"].to_numpy()
):
    raise ValueError(
        "Pass threshold does not match dataset."
    )

print("\nPass Threshold Verified:", PASS_THRESHOLD)

# 9. Convert predicted marks to pass/fail
actual_result = np.where(
    predictions["Actual Marks"] >= PASS_THRESHOLD,
    "Pass",
    "Fail"
)

predicted_result = np.where(
    predictions["Predicted Marks"] >= PASS_THRESHOLD,
    "Pass",
    "Fail"
)

# 10. Classification metrics
accuracy = accuracy_score(
    actual_result,
    predicted_result
)

precision = precision_score(
    actual_result,
    predicted_result,
    pos_label="Fail",
    zero_division=0
)

recall = recall_score(
    actual_result,
    predicted_result,
    pos_label="Fail",
    zero_division=0
)

f1 = f1_score(
    actual_result,
    predicted_result,
    pos_label="Fail",
    zero_division=0
)

print("\n========== CLASSIFICATION RESULTS ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Fail Precision:", round(precision, 4))
print("Fail Recall:", round(recall, 4))
print("Fail F1 Score:", round(f1, 4))

print("\nClassification Report:")

print(
    classification_report(
        actual_result,
        predicted_result,
        zero_division=0
    )
)

# 11. Confusion matrix
cm = confusion_matrix(
    actual_result,
    predicted_result,
    labels=["Fail", "Pass"]
)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Fail", "Pass"],
    yticklabels=["Fail", "Pass"]
)

plt.xlabel("Predicted Result")
plt.ylabel("Actual Result")
plt.title("Pass / Fail Confusion Matrix")
plt.tight_layout()

plt.savefig(
    ASSETS_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

# 12. Save classification metrics
classification_metrics = {
    "Accuracy": float(accuracy),
    "Fail Precision": float(precision),
    "Fail Recall": float(recall),
    "Fail F1 Score": float(f1),
    "Confusion Matrix": cm.tolist(),
    "Pass Threshold": PASS_THRESHOLD
}

with open(
    MODELS_DIR / "classification_metrics.json",
    "w"
) as file:

    json.dump(
        classification_metrics,
        file,
        indent=4
    )

# 13. Final status
print("\nModel Evaluation Completed Successfully!")
print("9 Evaluation Graphs Generated!")
print("Classification Metrics Saved Successfully!")