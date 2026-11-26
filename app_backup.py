import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json

from pathlib import Path
from datetime import datetime

from predict import (
    predict_performance,
    get_suggestions
)

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EduPredict",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

# ==========================================
# 3. LOAD DATA AND MODEL RESULTS
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(
        DATA_DIR / "student_performance_cleaned.csv"
    )


@st.cache_data
def load_results():

    comparison = pd.read_csv(
        MODELS_DIR / "model_comparison.csv"
    )

    predictions = pd.read_csv(
        MODELS_DIR / "test_predictions.csv"
    )

    with open(MODELS_DIR / "metrics.json") as file:
        metrics = json.load(file)

    with open(
        MODELS_DIR / "classification_metrics.json"
    ) as file:
        classification = json.load(file)

    return comparison, predictions, metrics, classification


df = load_data()

comparison, predictions, metrics, classification = load_results()

# ==========================================
# 4. PROFESSIONAL CSS STYLING
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #f1f5f9;
    color: #17243a;
}

[data-testid="stSidebar"] {
    background-color: #102039;
}

[data-testid="stSidebar"] * {
    color: #ffffff;
}

[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #e2e8f0;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.04);
}

[data-testid="stMetricValue"] {
    color: #1d4ed8;
    font-weight: 750;
}

[data-testid="stMetricLabel"] {
    color: #64748b;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 9px;
    min-height: 45px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}

.hero {
    background: linear-gradient(
        120deg, #102039, #2563eb
    );
    color: white;
    padding: 30px;
    border-radius: 16px;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    margin: 0;
}

.hero p {
    color: #dbeafe;
    margin-bottom: 0;
}

.result-card {
    background-color: white;
    border-radius: 15px;
    padding: 24px;
    border: 1px solid #e2e8f0;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 5. SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

if "suggestions" not in st.session_state:
    st.session_state.suggestions = []

# ==========================================
# 6. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.title("🎓 EduPredict")

    st.caption("STUDENT ANALYTICS SYSTEM")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "🎯 Predict Performance",
            "📊 Dataset Analysis",
            "📈 Model Evaluation",
            "📋 Prediction History",
            "ℹ️ About Project"
        ]
    )

    st.divider()

    st.write("**Machine Learning Model**")

    st.success(metrics["Best Model"])

    st.write(
        f"Accuracy: {classification['Accuracy'] * 100:.2f}%"
    )

    st.write("Dataset: 100,000 students")

# ==========================================
# 7. HELPER FUNCTIONS
# ==========================================

def hero(title, subtitle):

    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_image(filename, caption=None):

    path = ASSETS_DIR / filename

    if path.exists():

        st.image(
            str(path),
            caption=caption,
            use_container_width=True
        )

    else:

        st.warning(f"Graph not found: {filename}")


# ==========================================
# 8. DASHBOARD PAGE
# ==========================================

if page == "🏠 Dashboard":

    hero(
        "Student Performance Dashboard",
        "Machine learning based academic analytics system"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Students",
        f"{len(df):,}"
    )

    col2.metric(
        "Average Marks",
        f"{df['FinalGrade'].mean():.2f}"
    )

    col3.metric(
        "Pass Percentage",
        f"{df['Result'].eq('Pass').mean()*100:.2f}%"
    )

    col4.metric(
        "Model Accuracy",
        f"{classification['Accuracy']*100:.2f}%"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        grade_counts = (
            df["Grade"]
            .value_counts()
            .sort_index()
            .reset_index()
        )

        grade_counts.columns = [
            "Grade",
            "Students"
        ]

        fig = px.bar(
            grade_counts,
            x="Grade",
            y="Students",
            color="Grade",
            title="Student Grade Distribution",
            template="plotly_white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        result_counts = (
            df["Result"]
            .value_counts()
            .reset_index()
        )

        result_counts.columns = [
            "Result",
            "Students"
        ]

        fig = px.pie(
            result_counts,
            names="Result",
            values="Students",
            hole=0.55,
            title="Pass and Fail Distribution",
            color="Result",
            color_discrete_map={
                "Pass": "#16a34a",
                "Fail": "#dc2626"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            df,
            x="FinalGrade",
            nbins=30,
            title="Final Marks Distribution",
            template="plotly_white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        sample = df.sample(
            min(3000, len(df)),
            random_state=42
        )

        fig = px.scatter(
            sample,
            x="StudyHoursPerWeek",
            y="FinalGrade",
            color="Result",
            title="Study Hours vs Final Marks",
            template="plotly_white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Student Dataset Preview")

    st.dataframe(
        df.drop(columns=["Name", "StudentID"]).head(100),
        use_container_width=True,
        hide_index=True
    )

# ==========================================
# 9. STUDENT PREDICTION PAGE
# ==========================================

elif page == "🎯 Predict Performance":

    hero(
        "Predict Student Performance",
        "Enter student details to predict final academic marks"
    )

    with st.form("prediction_form"):

        st.subheader("Student Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            student_name = st.text_input(
                "Student Name (Optional)"
            )

            age = st.number_input(
                "Age",
                min_value=int(df["Age"].min()),
                max_value=int(df["Age"].max()),
                value=20
            )

            gender = st.selectbox(
                "Gender",
                sorted(df["Gender"].unique())
            )

            attendance = st.slider(
                "Attendance Rate (%)",
                min_value=float(df["AttendanceRate"].min()),
                max_value=float(df["AttendanceRate"].max()),
                value=85.0,
                step=0.1
            )

        with col2:

            study_hours = st.slider(
                "Study Hours Per Week",
                min_value=float(df["StudyHoursPerWeek"].min()),
                max_value=float(df["StudyHoursPerWeek"].max()),
                value=20.0,
                step=0.1
            )

            sleep_hours = st.slider(
                "Sleep Hours Per Day",
                min_value=float(df["SleepHoursPerDay"].min()),
                max_value=float(df["SleepHoursPerDay"].max()),
                value=7.0,
                step=0.1
            )

            previous_grade = st.slider(
                "Previous Grade",
                min_value=float(df["PreviousGrade"].min()),
                max_value=float(df["PreviousGrade"].max()),
                value=75.0,
                step=0.1
            )

        with col3:

            extracurricular = st.number_input(
                "Extracurricular Activities",
                min_value=int(df["ExtracurricularActivities"].min()),
                max_value=int(df["ExtracurricularActivities"].max()),
                value=2
            )

            parental_support = st.selectbox(
                "Parental Support",
                sorted(df["ParentalSupport"].unique())
            )

            online_classes = st.selectbox(
                "Online Classes Taken",
                sorted(df["OnlineClassesTaken"].unique())
            )

        submitted = st.form_submit_button(
            "Predict Student Performance"
        )

    if submitted:

        try:

            result = predict_performance(
                age=age,
                attendance=attendance,
                study_hours=study_hours,
                sleep_hours=sleep_hours,
                previous_grade=previous_grade,
                extracurricular=extracurricular,
                gender=gender,
                parental_support=parental_support,
                online_classes=online_classes
            )

            suggestions = get_suggestions(
                attendance=attendance,
                study_hours=study_hours,
                sleep_hours=sleep_hours,
                previous_grade=previous_grade
            )

            st.session_state.last_prediction = result

            st.session_state.suggestions = suggestions

            st.session_state.history.append({
                "Date": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "Student": student_name or "Anonymous",
                "Age": age,
                "Attendance": attendance,
                "Study Hours": study_hours,
                "Sleep Hours": sleep_hours,
                "Previous Grade": previous_grade,
                **result
            })

        except Exception as error:

            st.error(str(error))

    if st.session_state.last_prediction:

        result = st.session_state.last_prediction

        st.divider()

        st.subheader("Prediction Result")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Final Marks",
            f"{result['Predicted Marks']:.2f}/100"
        )

        col2.metric(
            "Predicted Grade",
            result["Grade"]
        )

        col3.metric(
            "Predicted Result",
            result["Result"]
        )

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=result["Predicted Marks"],
                title={"text": "Predicted Academic Score"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#2563eb"},
                    "steps": [
                        {
                            "range": [0, 60],
                            "color": "#fee2e2"
                        },
                        {
                            "range": [60, 80],
                            "color": "#fef3c7"
                        },
                        {
                            "range": [80, 100],
                            "color": "#dcfce7"
                        }
                    ],
                    "threshold": {
                        "line": {
                            "color": "#dc2626",
                            "width": 4
                        },
                        "value": 60
                    }
                }
            )
        )

        fig.update_layout(height=320)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        if result["Result"] == "Pass":

            st.success(
                "The student is predicted to pass."
            )

        else:

            st.warning(
                "The student may benefit from additional academic support."
            )

        st.subheader("Academic Suggestions")

        for suggestion in st.session_state.suggestions:

            st.info(suggestion)

        st.caption(
            "Predictions are estimates, not guaranteed outcomes. "
            "Suggestions are rule-based."
        )

# ==========================================
# 10. DATASET ANALYSIS PAGE
# ==========================================

elif page == "📊 Dataset Analysis":

    hero(
        "Dataset Analysis",
        "Data preprocessing and exploratory data analysis"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{len(df):,}")

    col2.metric("Total Columns", len(df.columns))

    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    col4.metric(
        "Duplicate Records",
        int(df.duplicated().sum())
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Dataset",
        "Statistics",
        "EDA Graphs",
        "Outlier Handling"
    ])

    with tab1:

        st.subheader("Cleaned Student Dataset")

        selected_rows = st.selectbox(
            "Number of records",
            [100, 500, 1000, 5000]
        )

        public_df = df.drop(
            columns=["Name", "StudentID"]
        )

        st.dataframe(
            public_df.head(selected_rows),
            use_container_width=True
        )

        st.download_button(
            "Download De-identified Dataset",
            data=public_df.to_csv(index=False).encode("utf-8"),
            file_name="student_performance_analysis.csv",
            mime="text/csv"
        )

    with tab2:

        st.subheader("Descriptive Statistics")

        st.dataframe(
            df.drop(columns=["StudentID"]).describe(),
            use_container_width=True
        )

        numeric_df = df.select_dtypes(
            include="number"
        ).drop(columns=["StudentID"])

        fig = px.imshow(
            numeric_df.corr(),
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            title="Feature Correlation Heatmap",
            aspect="auto"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with tab3:

        graphs = [
            "gender_distribution.png",
            "final_grade_distribution.png",
            "pass_fail_distribution.png",
            "grade_distribution.png",
            "correlation_heatmap.png",
            "study_hours_vs_marks.png",
            "attendance_vs_marks.png",
            "parental_support.png",
            "sleep_hours_vs_marks.png",
            "previous_vs_final_grade.png"
        ]

        cols = st.columns(2)

        for i, graph in enumerate(graphs):

            with cols[i % 2]:

                show_image(graph)

    with tab4:

        st.subheader("IQR Outlier Handling")

        original_df = pd.read_csv(
            DATA_DIR / "student_performance_100000.csv"
        )

        columns = [
            "AttendanceRate",
            "StudyHoursPerWeek",
            "SleepHoursPerDay",
            "PreviousGrade"
        ]

        cleaning_report = []

        for col in columns:

            q1 = original_df[col].quantile(0.25)
            q3 = original_df[col].quantile(0.75)

            iqr = q3 - q1

            lower = round(q1 - 1.5 * iqr, 10)
            upper = round(q3 + 1.5 * iqr, 10)

            before = (
                (original_df[col] < lower) |
                (original_df[col] > upper)
            ).sum()

            after = (
                (df[col] < lower) |
                (df[col] > upper)
            ).sum()

            cleaning_report.append({
                "Feature": col,
                "Before Cleaning": int(before),
                "After Cleaning": int(after)
            })

        report = pd.DataFrame(cleaning_report)

        st.metric(
            "Total Outlier Values Handled",
            int(
                (
                    report["Before Cleaning"] -
                    report["After Cleaning"]
                ).sum()
            )
        )

        st.dataframe(
            report,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            report,
            x="Feature",
            y=[
                "Before Cleaning",
                "After Cleaning"
            ],
            barmode="group",
            title="Before and After Outlier Handling"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        cols = st.columns(2)

        for i, col in enumerate(columns):

            with cols[i % 2]:

                show_image(
                    f"{col}_outlier_comparison.png"
                )

# ==========================================
# 11. MODEL EVALUATION PAGE
# ==========================================

elif page == "📈 Model Evaluation":

    hero(
        "Machine Learning Model Evaluation",
        "Comparison of trained machine learning algorithms"
    )

    st.success(
        f"Selected Model: {metrics['Best Model']}"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "R² Score",
        f"{metrics['R2 Score']:.4f}"
    )

    col2.metric(
        "MAE",
        f"{metrics['MAE']:.4f}"
    )

    col3.metric(
        "RMSE",
        f"{metrics['RMSE']:.4f}"
    )

    col4.metric(
        "Pass/Fail Accuracy",
        f"{classification['Accuracy']*100:.2f}%"
    )

    st.subheader("Model Comparison")

    st.dataframe(
        comparison.round(4),
        use_container_width=True,
        hide_index=True
    )

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            comparison,
            x="Model",
            y="R2 Score",
            color="Model",
            title="Validation R² Score Comparison"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        fig = px.bar(
            comparison,
            x="Model",
            y="RMSE",
            color="Model",
            title="Validation RMSE Comparison"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Classification Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Fail Precision",
        f"{classification['Fail Precision']*100:.2f}%"
    )

    col2.metric(
        "Fail Recall",
        f"{classification['Fail Recall']*100:.2f}%"
    )

    col3.metric(
        "Fail F1 Score",
        f"{classification['Fail F1 Score']*100:.2f}%"
    )

    fig = px.imshow(
        classification["Confusion Matrix"],
        x=["Fail", "Pass"],
        y=["Fail", "Pass"],
        text_auto=True,
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted Result",
            "y": "Actual Result"
        },
        title="Confusion Matrix"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Fail is the positive class. "
        "Accuracy alone does not describe at-risk student detection."
    )

    st.subheader("Actual vs Predicted Marks")

    sample = predictions.sample(
        min(3000, len(predictions)),
        random_state=42
    )

    fig = px.scatter(
        sample,
        x="Actual Marks",
        y="Predicted Marks",
        opacity=0.4,
        title="Actual vs Predicted Performance"
    )

    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=100,
        y1=100,
        line={
            "color": "red",
            "dash": "dash"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        predictions.head(100),
        use_container_width=True
    )

    st.download_button(
        "Download Actual vs Predicted Results",
        data=predictions.to_csv(index=False).encode("utf-8"),
        file_name="test_predictions.csv",
        mime="text/csv"
    )

    st.subheader("Evaluation Graphs")

    graphs = [
        "model_r2_comparison.png",
        "model_rmse_comparison.png",
        "model_mae_comparison.png",
        "model_mse_comparison.png",
        "actual_vs_predicted.png",
        "residual_analysis.png",
        "error_distribution.png",
        "prediction_line_graph.png",
        "confusion_matrix.png"
    ]

    cols = st.columns(2)

    for i, graph in enumerate(graphs):

        with cols[i % 2]:

            show_image(graph)

# ==========================================
# 12. PREDICTION HISTORY PAGE
# ==========================================

elif page == "📋 Prediction History":

    hero(
        "Prediction History",
        "Review and download previous student predictions"
    )

    if not st.session_state.history:

        st.info(
            "No predictions yet. "
            "Visit Predict Performance to make a prediction."
        )

    else:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.metric(
            "Total Predictions",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Prediction History",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state.history = []
            st.session_state.last_prediction = None
            st.session_state.suggestions = []

            st.rerun()

    st.caption(
        "History is stored for the current browser session."
    )

# ==========================================
# 13. ABOUT PROJECT PAGE
# ==========================================

elif page == "ℹ️ About Project":

    hero(
        "About EduPredict",
        "Machine Learning Based Student Performance Prediction"
    )

    st.subheader("Project Overview")

    st.write("""
    EduPredict is a machine learning based student
    performance prediction system designed to
    analyze academic factors and predict final marks.

    The system uses student attendance, study hours,
    sleep hours, previous academic performance,
    parental support, and other attributes.
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    - Seaborn
    - Plotly
    - Streamlit
    - Joblib
    """)

    st.subheader("Machine Learning Algorithms")

    st.markdown("""
    - Linear Regression
    - Random Forest Regression
    - Histogram Gradient Boosting Regression
    """)

    st.subheader("Project Methodology")

    st.code("""
Original Dataset
       ↓
Data Cleaning
       ↓
IQR Outlier Handling
       ↓
Exploratory Data Analysis
       ↓
Feature Selection and Encoding
       ↓
Training / Validation / Testing
       ↓
Machine Learning Model Comparison
       ↓
Best Model Selection
       ↓
Student Performance Prediction
       ↓
Streamlit Web Application
    """, language="text")

    st.subheader("Dataset Information")

    st.write("Total Records:", len(df))

    st.write("Total Attributes:", len(df.columns))

    st.write("Best Model:", metrics["Best Model"])

    st.subheader("Project Limitations")

    st.write("""
    The model is intended for educational demonstration.
    Predictions are estimates, not guaranteed outcomes.
    Outlier bounds were calculated before splitting the
    dataset. Model fairness has not been independently
    evaluated, and failing-student recall is limited.
    """)

# ==========================================
# 14. WEBSITE FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#64748b;
        padding:15px;
    ">
        EduPredict | Student Performance Prediction System
        <br>
        Developed using Python and Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)