import streamlit as st
import pandas as pd
import pickle
import plotly.express as px

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="Milk Quality AI Dashboard",
    page_icon="🥛",
    layout="wide"
)

# ---------------- STYLE ---------------- #

st.markdown("""
<style>
.main {
background-color:#f5f7fa;
}

[data-testid="stSidebar"] {
background-color:#1f2c3d;
color:white;
}

h1 {
color:#2c3e50;
}
</style>
""", unsafe_allow_html=True)

st.title("🥛 Milk Quality AI Dashboard")

# ---------------- LOAD DATA ---------------- #

df = pd.read_csv(r"C:\Users\user\Milk-Price-Quality-Prediction\Data\milknew.csv")

# ---------------- SIDEBAR ---------------- #

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["📂 Dataset","🔍 EDA Analysis","🤖 Prediction"]
)

# ---------------- DATASET ---------------- #

if page == "📂 Dataset":

    st.header("Dataset Overview")

    col1,col2,col3 = st.columns(3)

    col1.metric("Rows",df.shape[0])
    col2.metric("Columns",df.shape[1])
    col3.metric("Unique Grades",df["Grade"].nunique())

    st.markdown("---")

    st.subheader("Dataset Preview")

    st.dataframe(df,use_container_width=True)

    st.subheader("Dataset Summary")

    st.dataframe(df.describe(),use_container_width=True)

# ---------------- EDA ---------------- #

elif page == "🔍 EDA Analysis":

    st.header("Interactive EDA")

    tab1,tab2,tab3 = st.tabs(["Histogram","Boxplot","Correlation"])

    with tab1:

        feature = st.selectbox(
            "Select Feature",
            ["pH","Temprature","Colour"]
        )

        fig = px.histogram(
            df,
            x=feature,
            color="Grade",
            nbins=30,
            title=f"{feature} Distribution",
            color_discrete_sequence=px.colors.qualitative.Set2
        )

        st.plotly_chart(fig,use_container_width=True)

    with tab2:

        feature = st.selectbox(
            "Select Feature for Boxplot",
            ["pH","Temprature","Colour"]
        )

        fig = px.box(
            df,
            x="Grade",
            y=feature,
            color="Grade",
            color_discrete_sequence=px.colors.qualitative.Bold
        )

        st.plotly_chart(fig,use_container_width=True)

    with tab3:

        df_encoded = df.copy()

        df_encoded["Grade"] = df_encoded["Grade"].map({
            "low":0,
            "medium":1,
            "high":2
        })

        fig = px.imshow(
            df_encoded.corr(),
            text_auto=True,
            color_continuous_scale="RdBu"
        )

        st.plotly_chart(fig,use_container_width=True)

# ---------------- PREDICTION ---------------- #

elif page == "🤖 Prediction":

    st.header("Milk Quality Prediction")

    model = pickle.load(open(r"C:\Users\user\Milk-Price-Quality-Prediction\Model\model.pkl","rb"))

    col1,col2 = st.columns(2)

    with col1:

        ph = st.slider("pH",0.0,14.0,6.5)

        temperature = st.slider("Temperature",30,100,40)

        taste = st.selectbox("Taste",[0,1])

        odor = st.selectbox("Odor",[0,1])

    with col2:

        fat = st.selectbox("Fat",[0,1])

        turbidity = st.selectbox("Turbidity",[0,1])

        colour = st.slider("Colour",240,255,250)

    if st.button("Predict Milk Quality"):

        input_data = [[ph,temperature,taste,odor,fat,turbidity,colour]]

        prediction = model.predict(input_data)[0]

        if prediction == 0:
            result="Low Quality Milk"

        elif prediction == 1:
            result="Medium Quality Milk"

        else:
            result="High Quality Milk"

        st.success(f"Prediction Result: {result}")