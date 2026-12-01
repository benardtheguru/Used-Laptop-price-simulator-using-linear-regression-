import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder



st.set_page_config(page_title="Used Laptop Price Simulator", page_icon="kaiser")
st.title("Used Laptop Price Simulator")
st.write("Enter the laptop's details and get an estimated resale price.")


@st.cache_data
def load_data():
    return pd.read_csv("laptops.csv").dropna()


@st.cache_resource
def train_model(df):
    X = df.drop(columns=["price"])
    y = df["price"]
    cat_cols = X.select_dtypes(include="object").columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
        remainder="passthrough",
    )
    model = Pipeline([("pre", pre), ("reg", LinearRegression())])
    model.fit(X, y)
    return model, cat_cols, num_cols


df = load_data()
model, cat_cols, num_cols = train_model(df)

with st.form("laptop_form"):
    inputs = {}
    for col in df.drop(columns=["price"]).columns:
        label = col.replace("_", " ").title()
        if col in cat_cols:
            inputs[col] = st.selectbox(label, sorted(df[col].unique()))
        else:
            inputs[col] = st.number_input(
                label,
                min_value=float(df[col].min()),
                max_value=float(df[col].max()),
                value=float(df[col].median()),
            )
    submitted = st.form_submit_button("Estimate price")

if submitted:
    prediction = model.predict(pd.DataFrame([inputs]))[0]
    st.success(f"Estimated price: {max(prediction, 0):,.2f}")