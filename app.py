
import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Wine Quality",
    page_icon="🍷"
)

# Title
st.title("Wine Quality")

st.header("Feature Information About Wine Quality")

st.subheader("User Information")

st.text("We are using Streamlit for ML prediction")

# User Information
name = st.text_input("Enter Name")

if name:
    st.write("Name:", name)

st.info("Enter the wine details below")

st.success("Good Prediction")

st.warning("Bad Prediction")

# Metrics
st.metric("Average", 250)
st.metric("Sum", 250)

# Other Input Widgets
age = st.number_input("Enter Age", min_value=1, max_value=100)

hours = st.slider("Hours", 0, 24)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

st.radio(
    "Gender",
    ["Male", "Female"]
)

@st.cache_resource
def load_model():
    return joblib.load("wine_quality.pkl")

model = load_model()

st.title("Wine Quality Checker")

st.subheader("User Inputs")

with st.form("inputs"):

    name = st.text_input("Enter Name")

    col1, col2 = st.columns(2)

    with col1:
        fixed = st.number_input(
            "Fixed Acidity",
            min_value=3.0,
            max_value=16.0,
            value=7.0
        )

        volatile = st.number_input(
            "Volatile Acidity",
            min_value=0.1,
            max_value=1.2,
            value=0.5
        )

        citric = st.number_input(
            "Citric Acid",
            min_value=0.0,
            max_value=1.0,
            value=0.3
        )

        residual = st.number_input(
            "Residual Sugar",
            min_value=0.0,
            value=2.0
        )

        chlorides = st.number_input(
            "Chlorides",
            min_value=0.0,
            value=0.07
        )

        free_sulfur = st.number_input(
            "Free Sulfur Dioxide",
            min_value=0.0,
            value=15.0
        )

    with col2:
        total_sulfur = st.number_input(
            "Total Sulfur Dioxide",
            min_value=0.0,
            value=46.0
        )

        density = st.number_input(
            "Density",
            min_value=0.0,
            value=0.996
        )

        ph = st.number_input(
            "pH",
            min_value=0.0,
            max_value=14.0,
            value=3.3
        )

        sulphates = st.number_input(
            "Sulphates",
            min_value=0.0,
            value=0.6
        )

        alcohol = st.number_input(
            "Alcohol",
            min_value=0.0,
            value=10.0
        )

    submit = st.form_submit_button("Predict Quality")

if submit:

    data = pd.DataFrame([{
        "fixed acidity": fixed,
        "volatile acidity": volatile,
        "citric acid": citric,
        "residual sugar": residual,
        "chlorides": chlorides,
        "free sulfur dioxide": free_sulfur,
        "total sulfur dioxide": total_sulfur,
        "density": density,
        "pH": ph,
        "sulphates": sulphates,
        "alcohol": alcohol
    }])

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.success("Good Quality")
    else:
        st.warning("Bad Quality")

    st.write("User Name:", name)

