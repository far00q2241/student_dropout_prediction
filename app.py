import streamlit as st
import pandas as pd
import joblib


# =========================================================
# Load Model
# =========================================================

model = joblib.load("student_dropout_model.pkl")


# =========================================================
# Page Configuration
# =========================================================

st.set_page_config(
    page_title="Student Dropout Prediction",
    page_icon="🎓",
    layout="centered"
)


# =========================================================
# Title
# =========================================================

st.title("🎓 Student Dropout Prediction")

st.write(
    "Enter the student details below to predict whether "
    "the student is likely to drop out."
)


# =========================================================
# Student Information
# =========================================================

st.subheader("Student Information")

age = st.number_input(
    "Age",
    min_value=15,
    max_value=100,
    value=20
)

family_income = st.number_input(
    "Family Income",
    min_value=0.0,
    value=50000.0
)

study_hours = st.number_input(
    "Study Hours per Day",
    min_value=0.0,
    max_value=24.0,
    value=4.0
)

attendance_rate = st.number_input(
    "Attendance Rate (%)",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

assignment_delay = st.number_input(
    "Assignment Delay Days",
    min_value=0,
    max_value=100,
    value=2
)

travel_time = st.number_input(
    "Travel Time (Minutes)",
    min_value=0,
    max_value=300,
    value=30
)

stress_index = st.number_input(
    "Stress Index",
    min_value=0.0,
    max_value=100.0,
    value=50.0
)

gpa = st.number_input(
    "GPA",
    min_value=0.0,
    max_value=10.0,
    value=7.0
)

semester_gpa = st.number_input(
    "Semester GPA",
    min_value=0.0,
    max_value=10.0,
    value=7.0
)

cgpa = st.number_input(
    "CGPA",
    min_value=0.0,
    max_value=10.0,
    value=7.0
)

parental_education = st.number_input(
    "Parental Education",
    min_value=0,
    value=1
)


# =========================================================
# Categorical Information
# =========================================================

st.subheader("Additional Information")

gender = st.selectbox(
    "Gender",
    ["Female", "Male"]
)

internet_access = st.selectbox(
    "Internet Access",
    ["No", "Yes"]
)

part_time_job = st.selectbox(
    "Part-Time Job",
    ["No", "Yes"]
)

scholarship = st.selectbox(
    "Scholarship",
    ["No", "Yes"]
)

semester_year = st.selectbox(
    "Semester Year",
    [1, 2, 3, 4]
)

department = st.selectbox(
    "Department",
    [
        "Business",
        "CS",
        "Engineering",
        "Science"
    ]
)


# =========================================================
# Feature Columns
# =========================================================

feature_columns = [
    "Age",
    "Family_Income",
    "Study_Hours_per_Day",
    "Attendance_Rate",
    "Assignment_Delay_Days",
    "Travel_Time_Minutes",
    "Stress_Index",
    "GPA",
    "Semester_GPA",
    "CGPA",
    "Parental_Education",
    "Gender_Male",
    "Internet_Access_Yes",
    "Part_Time_Job_Yes",
    "Scholarship_Yes",
    "Semester_Year 2",
    "Semester_Year 3",
    "Semester_Year 4",
    "Department_Business",
    "Department_CS",
    "Department_Engineering",
    "Department_Science"
]


# =========================================================
# Create Input Data
# =========================================================

input_data = {
    "Age": age,

    "Family_Income": family_income,

    "Study_Hours_per_Day": study_hours,

    "Attendance_Rate": attendance_rate,

    "Assignment_Delay_Days": assignment_delay,

    "Travel_Time_Minutes": travel_time,

    "Stress_Index": stress_index,

    "GPA": gpa,

    "Semester_GPA": semester_gpa,

    "CGPA": cgpa,

    "Parental_Education": parental_education,

    "Gender_Male": (
        1 if gender == "Male" else 0
    ),

    "Internet_Access_Yes": (
        1 if internet_access == "Yes" else 0
    ),

    "Part_Time_Job_Yes": (
        1 if part_time_job == "Yes" else 0
    ),

    "Scholarship_Yes": (
        1 if scholarship == "Yes" else 0
    ),

    "Semester_Year 2": (
        1 if semester_year == 2 else 0
    ),

    "Semester_Year 3": (
        1 if semester_year == 3 else 0
    ),

    "Semester_Year 4": (
        1 if semester_year == 4 else 0
    ),

    "Department_Business": (
        1 if department == "Business" else 0
    ),

    "Department_CS": (
        1 if department == "CS" else 0
    ),

    "Department_Engineering": (
        1 if department == "Engineering" else 0
    ),

    "Department_Science": (
        1 if department == "Science" else 0
    )
}


# =========================================================
# Create DataFrame
# =========================================================

input_df = pd.DataFrame([input_data])


# Ensure exact feature order
input_df = input_df[feature_columns]


# =========================================================
# Prediction
# =========================================================

if st.button("🔍 Predict Dropout", use_container_width=True):

    # Prediction
    prediction = model.predict(input_df)[0]

    # Prediction probability
    probability = model.predict_proba(input_df)[0]


    # =====================================================
    # Prediction Result
    # =====================================================

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error(
            "⚠️ Student is likely to drop out."
        )

    else:

        st.success(
            "✅ Student is unlikely to drop out."
        )


    # =====================================================
    # Prediction Probability
    # =====================================================

    st.subheader("Prediction Probability")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "No Dropout",
            f"{probability[0] * 100:.2f}%"
        )

    with col2:

        st.metric(
            "Dropout",
            f"{probability[1] * 100:.2f}%"
        )


# =========================================================
# Footer
# =========================================================

st.divider()

st.caption(
    "This machine learning application is intended for "
    "educational purposes and should not be used as a "
    "definitive assessment of student outcomes."
)
