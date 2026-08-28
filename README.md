# 🎓 Student Dropout Prediction

## Overview

This project predicts whether a student is likely to **drop out or continue their studies** using machine learning.

A **Logistic Regression** model with **StandardScaler** is used for prediction and deployed using **Streamlit**.

## Features

* Age
* Family Income
* Study Hours per Day
* Attendance Rate
* Assignment Delay Days
* Travel Time
* Stress Index
* GPA
* Semester GPA
* CGPA
* Parental Education
* Gender
* Internet Access
* Part-Time Job
* Scholarship
* Semester Year
* Department

## Model

**Logistic Regression**

The model is evaluated using:

* F1 Score
* Recall
* Balanced Accuracy
* ROC-AUC
* PR-AUC

### Cross-Validation Results

* F1 Score: **0.577**
* Recall: **0.752**
* Balanced Accuracy: **0.744**

## Technologies Used

* Python
* Pandas
* Scikit-learn
* Joblib
* Streamlit

## Run the Application

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Project Files

```text
app.py
student_dropout_model.pkl
requirements.txt
README.md
```

## Author

**Farooq Khan**
