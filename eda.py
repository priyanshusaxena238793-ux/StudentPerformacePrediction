import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"

ASSETS_DIR.mkdir(exist_ok=True)

# Load cleaned and original datasets
df = pd.read_csv(
    BASE_DIR / "data/student_performance_cleaned.csv"
)

original_df = pd.read_csv(
    BASE_DIR / "data/student_performance_100000.csv"
)

sns.set_theme(style="whitegrid")

# 1. Dataset information
print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# 2. Gender distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Gender")
plt.title("Student Gender Distribution")
plt.tight_layout()
plt.savefig(ASSETS_DIR / "gender_distribution.png", dpi=300)
plt.close()

# 3. Final marks distribution
plt.figure(figsize=(10, 5))
sns.histplot(df["FinalGrade"], bins=30, kde=True)
plt.title("Final Marks Distribution")
plt.xlabel("Final Marks")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig(ASSETS_DIR / "final_grade_distribution.png", dpi=300)
plt.close()

# 4. Pass and fail distribution
plt.figure(figsize=(8, 6))
df["Result"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Pass and Fail Distribution")
plt.ylabel("")
plt.tight_layout()
plt.savefig(ASSETS_DIR / "pass_fail_distribution.png", dpi=300)
plt.close()

# 5. Grade distribution
plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="Grade",
    order=sorted(df["Grade"].unique())
)
plt.title("Student Grade Distribution")
plt.tight_layout()
plt.savefig(ASSETS_DIR / "grade_distribution.png", dpi=300)
plt.close()

# 6. Correlation heatmap
numeric_df = df.select_dtypes(include="number")
numeric_df = numeric_df.drop(columns=["StudentID"])

plt.figure(figsize=(12, 8))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(ASSETS_DIR / "correlation_heatmap.png", dpi=300)
plt.close()

# 7. Study hours vs final marks
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df.sample(5000, random_state=42),
    x="StudyHoursPerWeek",
    y="FinalGrade",
    alpha=0.4
)
plt.title("Study Hours vs Final Marks")
plt.tight_layout()
plt.savefig(ASSETS_DIR / "study_hours_vs_marks.png", dpi=300)
plt.close()

# 8. Attendance vs final marks
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df.sample(5000, random_state=42),
    x="AttendanceRate",
    y="FinalGrade",
    alpha=0.4
)
plt.title("Attendance vs Final Marks")
plt.tight_layout()
plt.savefig(ASSETS_DIR / "attendance_vs_marks.png", dpi=300)
plt.close()

# 9. Parental support analysis
plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="ParentalSupport",
    y="FinalGrade"
)
plt.title("Parental Support vs Final Marks")
plt.tight_layout()
plt.savefig(ASSETS_DIR / "parental_support.png", dpi=300)
plt.close()

# 10. Sleep hours vs final marks
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df.sample(5000, random_state=42),
    x="SleepHoursPerDay",
    y="FinalGrade",
    alpha=0.4
)
plt.title("Sleep Hours vs Final Marks")
plt.tight_layout()
plt.savefig(ASSETS_DIR / "sleep_hours_vs_marks.png", dpi=300)
plt.close()

# 11. Previous grade vs final grade
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df.sample(5000, random_state=42),
    x="PreviousGrade",
    y="FinalGrade",
    alpha=0.4
)
plt.title("Previous Grade vs Final Grade")
plt.tight_layout()
plt.savefig(ASSETS_DIR / "previous_vs_final_grade.png", dpi=300)
plt.close()

# 12. Before and after outlier comparison
columns = [
    "AttendanceRate",
    "StudyHoursPerWeek",
    "SleepHoursPerDay",
    "PreviousGrade"
]

for col in columns:

    comparison = pd.DataFrame({
        "Before Cleaning": original_df[col],
        "After Cleaning": df[col]
    })

    plt.figure(figsize=(9, 5))
    sns.boxplot(data=comparison)
    plt.title(f"Outlier Comparison - {col}")
    plt.tight_layout()

    plt.savefig(
        ASSETS_DIR / f"{col}_outlier_comparison.png",
        dpi=300
    )

    plt.close()

# 13. Final EDA summary
print("\n========== EDA SUMMARY ==========")

print("Total Students:", len(df))
print("Total Columns:", len(df.columns))
print("Average Final Marks:", round(df["FinalGrade"].mean(), 2))
print("Highest Marks:", df["FinalGrade"].max())
print("Lowest Marks:", df["FinalGrade"].min())

print("\nPass and Fail Counts:")
print(df["Result"].value_counts())

print("\nGrade Distribution:")
print(df["Grade"].value_counts().sort_index())

print("\nCorrelation with Final Grade:")
print(
    numeric_df.corr()["FinalGrade"]
    .sort_values(ascending=False)
)

print("\nEDA Completed Successfully!")
print("All 14 Graphs Saved in Assets Folder.")