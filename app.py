
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="EduPro Forecasting",
    layout="wide"
)

st.title("EduPro Course Demand & Revenue Forecasting")
st.write("Predict future course enrollments and revenue.")

# Load saved models
enrollment_model = joblib.load(
    BASE / "models/enrollment_model.pkl"
)

revenue_model = joblib.load(
    BASE / "models/revenue_model.pkl"
)

latest = pd.read_pickle(
    BASE / "models/latest_course_data.pkl"
)

features = joblib.load(
    BASE / "models/features.pkl"
)

forecast = pd.read_csv(
    BASE / "reports/future_forecasts.csv"
)

importance = pd.read_csv(
    BASE / "reports/feature_importance.csv"
)

# Sidebar
page = st.sidebar.selectbox(
    "Select Module",
    [
        "Dashboard Overview",
        "Course Prediction",
        "Revenue Forecast",
        "Category Analysis",
        "Feature Importance"
    ]
)

# Dashboard Overview
if page == "Dashboard Overview":

    st.header("Dashboard Overview")

    col1, col2 = st.columns(2)

    col1.metric(
        "Predicted Enrollments",
        f"{forecast['EnrollmentCount'].sum():,.0f}"
    )

    col2.metric(
        "Predicted Revenue",
        f"{forecast['CourseRevenue'].sum():,.2f}"
    )

    monthly = forecast.groupby("Month")[
        ["EnrollmentCount", "CourseRevenue"]
    ].sum().reset_index()

    fig = px.line(
        monthly,
        x="Month",
        y="EnrollmentCount",
        title="Monthly Enrollment Forecast",
        markers=True
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(forecast)


# Course Prediction
elif page == "Course Prediction":

    st.header("Course Demand Prediction")

    course_id = st.selectbox(
        "Select Course",
        sorted(latest["CourseID"].unique())
    )

    row = latest[
        latest["CourseID"] == course_id
    ].iloc[[0]].copy()

    row["PreviousEnrollments"] = row["EnrollmentCount"]
    row["PreviousRevenue"] = row["CourseRevenue"]
    row["MonthNumber"] = (row["Month"] + 1).dt.month

    price = st.number_input(
        "Course Price",
        min_value=0.0,
        value=float(row["CoursePrice"].iloc[0])
    )

    duration = st.number_input(
        "Course Duration",
        min_value=0.1,
        value=float(row["CourseDuration"].iloc[0])
    )

    level = st.selectbox(
        "Course Level",
        ["Beginner", "Intermediate", "Advanced"]
    )

    row["CoursePrice"] = price
    row["CourseDuration"] = duration
    row["CourseLevel"] = level

    st.write(
        "Category",
        row["CourseCategory"].iloc[0]
    )

    if st.button("Predict"):

        X = row[features]

        enrollment = max(
            0, float(enrollment_model.predict(X)[0])
        )

        revenue = max(
            0, float(revenue_model.predict(X)[0])
        )

        st.metric(
            "Next Month Enrollment",
            f"{enrollment:,.1f}"
        )

        st.metric(
            "Next Month Revenue",
            f"{revenue:,.2f}"
        )

        st.caption(
            "Scenario estimates do not establish the causal effect of price changes."
        )


# Revenue Forecast
elif page == "Revenue Forecast":

    st.header("Revenue Forecast")

    revenue = forecast.groupby(
        "Month"
    )["CourseRevenue"].sum().reset_index()

    fig = px.line(
        revenue,
        x="Month",
        y="CourseRevenue",
        markers=True,
        title="Future Revenue"
    )

    st.plotly_chart(fig, use_container_width=True)


# Category Analysis
elif page == "Category Analysis":

    st.header("Category Analysis")

    category = forecast.groupby(
        "CourseCategory"
    )[["EnrollmentCount", "CourseRevenue"]].sum().reset_index()

    fig = px.bar(
        category,
        x="CourseCategory",
        y="CourseRevenue",
        title="Revenue by Category"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(category)


# Feature Importance
elif page == "Feature Importance":

    st.header("Feature Importance")

    fig = px.bar(
        importance.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Demand Prediction Drivers"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(importance)
