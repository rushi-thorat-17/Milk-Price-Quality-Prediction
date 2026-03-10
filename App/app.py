import streamlit as st
import pandas as pd
import pickle
import seaborn as sns
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(page_title="Milk Quality Prediction 🥛", layout="wide")

st.title("Milk Quality Prediction System 🥛")
st.write("Milk Quality Analysis and Prediction")

# Load Dataset (Your Path)
df = pd.read_csv(r"C:\Users\user\Milk-Price-Quality-Prediction\Data\milknew.csv")

# Sidebar Menu
menu = st.sidebar.selectbox(
    "Select Option",
    ["Dataset", "EDA", "Prediction"]
)

# ---------------- DATASET ---------------- #

if menu == "Dataset":

    st.subheader("Milk Quality Dataset")

    st.write(df)

    st.write("Dataset Shape:")
    st.write(df.shape)

    st.write("Dataset Description:")
    st.write(df.describe())


# ---------------- EDA ---------------- #

elif menu == "EDA":

    st.subheader("Exploratory Data Analysis")

    # Grade Distribution
    st.write("Milk Grade Distribution")

    fig, ax = plt.subplots()
    sns.countplot(x="Grade", data=df, ax=ax)
    st.pyplot(fig)

    # Histogram
    st.write("Feature Distribution")

    df.hist(figsize=(10,6))
    st.pyplot(plt.gcf())

    # Boxplot
    st.write("Boxplot of Numerical Features")

    fig2, ax2 = plt.subplots()
    sns.boxplot(data=df[["pH","Temprature","Colour"]], ax=ax2)
    st.pyplot(fig2)


# ---------------- PREDICTION ---------------- #

elif menu == "Prediction":

    st.subheader("Milk Quality Prediction")

    # Load model
    model = pickle.load(open(r"C:\Users\user\Milk-Price-Quality-Prediction\Model\model.pkl","rb"))

    # User Inputs
    ph = st.slider("pH", 0.0, 14.0, 6.5)

    temperature = st.slider("Temperature", 30, 100, 40)

    taste = st.selectbox("Taste", [0,1])

    odor = st.selectbox("Odor", [0,1])

    fat = st.selectbox("Fat", [0,1])

    turbidity = st.selectbox("Turbidity", [0,1])

    colour = st.slider("Colour", 240, 255, 250)

    # Prediction Button
    if st.button("Predict Milk Quality"):

        input_data = [[ph, temperature, taste, odor, fat, turbidity, colour]]

        prediction = model.predict(input_data)[0]

        # Decode result
        if prediction == 0:
            result = "Low Quality Milk"

        elif prediction == 1:
            result = "Medium Quality Milk"

        else:
            result = "High Quality Milk"

        st.success(f"Prediction Result: {result}")