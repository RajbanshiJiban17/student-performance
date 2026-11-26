
import os
import json
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="wide"
)


# ==========================================
# 2. PROJECT PATHS
# ==========================================

MODEL_PATH = "models/student_model.pkl"
FEATURE_PATH = "models/model_features.pkl"
METRICS_PATH = "models/evaluation_metrics.json"
DATA_PATH = "dataset/student_data.csv"
REPORT_DIR = "reports"


# ==========================================
# 3. APPLICATION HEADER
# ==========================================

st.title("🎓 Student Performance Prediction System")

st.caption(
    "Beginner AI & Data Science Project | Regression Dashboard"
)

st.divider()


# ==========================================
# 4. CHECK TRAINED MODEL
# ==========================================

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found!")
    st.info("First run: python train_model.py")
    st.stop()

if not os.path.exists(FEATURE_PATH):
    st.error("Model features file not found!")
    st.info("First run: python train_model.py")
    st.stop()


# Load trained model and features

try:
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURE_PATH)

except Exception as error:
    st.error(f"Could not load model: {error}")
    st.stop()


# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("📌 Navigation")

page = st.sidebar.radio(
    "Choose a page",
    [
        "Overview",
        "Manual Prediction",
        "CSV Prediction",
        "Model Insights"
    ]
)


# ==========================================
# 6. LOAD DATASET
# ==========================================

if os.path.exists(DATA_PATH):

    try:
        df = pd.read_csv(DATA_PATH)

    except Exception as error:
        st.error(f"Dataset loading error: {error}")
        df = pd.DataFrame()

else:
    df = pd.DataFrame()


# Expected model features

expected_features = [
    "study_hours",
    "attendance",
    "previous_marks",
    "assignment_score",
    "sleep_hours"
]


# ==========================================
# 7. OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.header("📊 Dataset Overview")

    if not df.empty:

        required_columns = [
            "final_marks",
            "attendance",
            "study_hours"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:

            st.error(
                f"Dataset columns missing: {missing_columns}"
            )

        else:

            # Dataset metrics

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Students",
                f"{len(df):,}"
            )

            col2.metric(
                "Average Final Marks",
                f"{df['final_marks'].mean():.2f}"
            )

            col3.metric(
                "Average Attendance",
                f"{df['attendance'].mean():.1f}%"
            )

            st.divider()

            # Dataset preview

            st.subheader("Dataset Preview")

            st.dataframe(
                df.head(20),
                use_container_width=True
            )

            # Final marks distribution

            st.subheader("Final Marks Distribution")

            fig, ax = plt.subplots(figsize=(9, 4))

            sns.histplot(
                df["final_marks"].dropna(),
                bins=20,
                kde=True,
                ax=ax
            )

            ax.set_xlabel("Final Marks")
            ax.set_ylabel("Number of Students")

            st.pyplot(fig)
            plt.close(fig)

            # Study hours vs final marks

            st.subheader("Study Hours vs Final Marks")

            fig, ax = plt.subplots(figsize=(9, 4))

            sns.scatterplot(
                data=df,
                x="study_hours",
                y="final_marks",
                ax=ax
            )

            ax.set_xlabel("Daily Study Hours")
            ax.set_ylabel("Final Marks")

            st.pyplot(fig)
            plt.close(fig)

    else:

        st.warning(
            "Dataset not found. Run python generate_dataset.py"
        )


# ==========================================
# 8. MANUAL PREDICTION PAGE
# ==========================================

elif page == "Manual Prediction":

    st.header("🔮 Predict One Student's Marks")

    st.write(
        "Enter the student's information to predict final marks."
    )

    col1, col2 = st.columns(2)

    with col1:

        study_hours = st.number_input(
            "Daily Study Hours",
            min_value=1.0,
            max_value=10.0,
            value=5.0,
            step=0.5
        )

        attendance = st.slider(
            "Attendance (%)",
            40,
            100,
            85
        )

        previous_marks = st.slider(
            "Previous Marks",
            0,
            100,
            70
        )

    with col2:

        assignment_score = st.slider(
            "Assignment Score",
            0,
            100,
            80
        )

        sleep_hours = st.number_input(
            "Sleep Hours",
            min_value=4.0,
            max_value=10.0,
            value=7.0,
            step=0.5
        )

    # Prediction button

    if st.button(
        "Predict Final Marks",
        type="primary"
    ):

        input_data = {
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_marks": previous_marks,
            "assignment_score": assignment_score,
            "sleep_hours": sleep_hours
        }

        input_df = pd.DataFrame([input_data])

        try:

            input_df = input_df[features]

            prediction = float(
                model.predict(input_df)[0]
            )

            prediction = max(
                0.0,
                min(100.0, prediction)
            )

            st.divider()

            st.subheader("Prediction Result")

            st.metric(
                "Predicted Final Marks",
                f"{prediction:.2f} / 100"
            )

            if prediction >= 40:

                st.success(
                    "Predicted Category: Pass"
                )

            else:

                st.warning(
                    "Predicted Category: Below 40"
                )

            st.progress(
                int(round(prediction))
            )

            st.caption(
                "This is a model estimate, not an official result "
                "or guarantee."
            )

        except Exception as error:

            st.error(
                f"Prediction error: {error}"
            )


# ==========================================
# 9. CSV BATCH PREDICTION PAGE
# ==========================================

elif page == "CSV Prediction":

    st.header("📁 Batch Prediction from CSV")

    st.write(
        "Upload a CSV containing the five input feature columns."
    )

    # Sample CSV template

    template = pd.DataFrame([
        {
            "study_hours": 5,
            "attendance": 85,
            "previous_marks": 70,
            "assignment_score": 80,
            "sleep_hours": 7
        }
    ])

    st.download_button(
        "Download Sample Input CSV",
        data=template.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="student_input_template.csv",
        mime="text/csv"
    )

    # Upload CSV

    uploaded_file = st.file_uploader(
        "Upload Student CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            upload_df = pd.read_csv(uploaded_file)

            missing = [
                col for col in features
                if col not in upload_df.columns
            ]

            if missing:

                st.error(
                    f"Required columns missing: {missing}"
                )

            elif upload_df.empty:

                st.warning(
                    "The uploaded CSV is empty."
                )

            else:

                input_df = upload_df[features].copy()

                # Convert columns to numeric

                input_df = input_df.apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if input_df.isnull().any().any():

                    st.error(
                        "Feature columns contain blank or "
                        "non-numeric values. Please correct "
                        "the CSV and upload it again."
                    )

                else:

                    # Predict all students

                    predictions = model.predict(input_df)

                    result_df = upload_df.copy()

                    result_df["predicted_final_marks"] = (
                        pd.Series(predictions)
                        .clip(0, 100)
                        .round(2)
                        .values
                    )

                    st.success(
                        "Predictions completed successfully!"
                    )

                    st.subheader("Prediction Results")

                    st.dataframe(
                        result_df,
                        use_container_width=True
                    )

                    # Download results

                    st.download_button(
                        "Download Prediction Results",
                        data=result_df.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="student_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as error:

            st.error(
                f"Could not process CSV: {error}"
            )


# ==========================================
# 10. MODEL INSIGHTS PAGE
# ==========================================

elif page == "Model Insights":

    st.header("📈 Model Evaluation and Insights")

    if os.path.exists(METRICS_PATH):

        try:

            with open(
                METRICS_PATH,
                "r"
            ) as file:

                metrics = json.load(file)

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "MAE",
                f"{metrics['MAE']:.2f}"
            )

            col2.metric(
                "RMSE",
                f"{metrics['RMSE']:.2f}"
            )

            col3.metric(
                "R² Score",
                f"{metrics['R2']:.3f}"
            )

            st.caption(
                f"Evaluation used {metrics['test_rows']} "
                "held-out test rows."
            )

        except Exception as error:

            st.error(
                f"Could not load evaluation metrics: {error}"
            )

    else:

        st.warning(
            "Metrics not found. Run python train_model.py first."
        )

    st.divider()

    # Model evaluation plots

    plots = [
        (
            "Actual vs Predicted",
            "actual_vs_predicted.png"
        ),
        (
            "Feature Importance",
            "feature_importance.png"
        ),
        (
            "Correlation Heatmap",
            "correlation_heatmap.png"
        )
    ]

    for title, filename in plots:

        path = os.path.join(
            REPORT_DIR,
            filename
        )

        if os.path.exists(path):

            st.subheader(title)

            st.image(
                path,
                use_container_width=True
            )

        else:

            st.info(
                f"{filename} not found in reports folder."
            )

    st.caption(
        "Feature importance describes how the fitted Random Forest "
        "used features. It does not prove cause and effect."
    )


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "Educational demonstration only. Do not use this synthetic "
    "model for real student grading, admissions or high-impact decisions."
)
