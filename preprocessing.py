import pandas as pd

# Load original dataset
df = pd.read_csv("data/student_performance_100000.csv")

print("Original Dataset Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Records:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# Columns for outlier handling
columns = [
    "AttendanceRate",
    "StudyHoursPerWeek",
    "SleepHoursPerDay",
    "PreviousGrade"
]

total_outliers = 0

# IQR method
for col in columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = round(Q1 - 1.5 * IQR, 10)
    upper = round(Q3 + 1.5 * IQR, 10)

    outliers = ((df[col] < lower) | (df[col] > upper)).sum()

    total_outliers += outliers

    print(col, "Outliers Before Cleaning:", outliers)

    df[col] = df[col].clip(lower=lower, upper=upper)

    remaining = ((df[col] < lower) | (df[col] > upper)).sum()

    print(col, "Outliers After Cleaning:", remaining)

# Export cleaned dataset
df.to_csv("data/student_performance_cleaned.csv", index=False)

print("\nTotal Outliers Handled:", total_outliers)
print("Cleaned Dataset Shape:", df.shape)
print("Remaining Missing Values:", df.isnull().sum().sum())
print("Dataset Cleaned Successfully!")