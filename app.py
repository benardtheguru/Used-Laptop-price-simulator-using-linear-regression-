from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ---- CHANGE THESE TO MATCH YOUR PROJECT ----
CSV_PATH = "laptops.csv"   # your dataset file name
TARGET = "price"           # the column your model predicts
CURRENCY = "$"
# --------------------------------------------

BASE_DIR = Path(__file__).parent

st.set_page_config(page_title="Used Laptop Price Simulator", page_icon="💻", layout="centered")

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=DM+Sans:wght@400;500;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'DM Sans', sans-serif; }
.stApp { background: #EEF1F5; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 760px; padding-top: 2rem; padding-bottom: 4rem; }
.hero { background: #0F1B2D; color: #F5F7FA; border-radius: 22px; padding: 2.2rem 2rem 2rem; margin-bottom: 1.6rem; position: relative; overflow: hidden; }
.hero h1 { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: clamp(2rem, 6vw, 3rem); line-height: 1.05; margin: 0 0 .7rem; color: #F5F7FA; letter-spacing: -0.02em; padding: 0; }
.hero p { margin: 0; max-width: 46ch; color: #B8C4D6; font-size: 1.02rem; line-height: 1.55; }
.hero::after { content: ""; position: absolute; right: -40px; top: -40px; width: 170px; height: 170px; border-radius: 50%; background: #FFD23F; }
.hero::before { content: ""; position: absolute; right: 38px; top: 38px; width: 14px; height: 14px; border-radius: 50%; background: #0F1B2D; z-index: 2; }
div[data-testid="stForm"] { background: #FFFFFF; border: 1px solid #DCE2EA; border-radius: 18px; padding: 1.6rem 1.5rem 1.2rem; }
label p { font-weight: 700 !important; font-size: .92rem !important; }
div[data-testid="stFormSubmitButton"] button { width: 100%; background: #0E7C86; color: #fff; border: 0; border-radius: 12px; padding: .8rem 1rem; font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.1rem; }
div[data-testid="stFormSubmitButton"] button:hover { background: #0A646C; color: #fff; border: 0; }
div[data-testid="stFormSubmitButton"] button:focus-visible { outline: 3px solid #FFD23F; outline-offset: 2px; }
.sticker-wrap { display: flex; justify-content: center; margin-top: 1.8rem; }
.sticker { background: #FFD23F; color: #0F1B2D; border: 3px dashed #0F1B2D; border-radius: 16px; padding: 1.3rem 2.4rem 1.5rem; text-align: center; transform: rotate(-2deg); box-shadow: 6px 6px 0 #0F1B2D; }
.sticker .tag { font-weight: 700; font-size: .95rem; }
.sticker .amount { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: clamp(2.4rem, 9vw, 3.8rem); line-height: 1.05; letter-spacing: -0.02em; }
.sticker .note { font-size: .82rem; margin-top: .4rem; opacity: .8; }
.footer { text-align: center; color: #5B6778; font-size: .85rem; margin-top: 2.2rem; }
</style>
"""

HERO = (
    '<div class="hero"><h1>What\'s your used laptop worth?</h1>'
    "<p>Fill in the laptop's details and get an estimated resale price, based on real listings.</p></div>"
)

st.markdown(STYLE, unsafe_allow_html=True)
st.markdown(HERO, unsafe_allow_html=True)


def find_csv():
    """Use CSV_PATH if it exists; otherwise use the only CSV in the folder."""
    path = BASE_DIR / CSV_PATH
    if path.exists():
        return path
    csvs = list(BASE_DIR.glob("*.csv"))
    if len(csvs) == 1:
        return csvs[0]
    return None


def find_target(columns):
    """Match the target column ignoring case, or fall back to any column containing 'price'."""
    lowered = {c.lower(): c for c in columns}
    if TARGET.lower() in lowered:
        return lowered[TARGET.lower()]
    for c in columns:
        if "price" in c.lower():
            return c
    return None


def is_number(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


@st.cache_data
def load_data(path_str):
    df = pd.read_csv(path_str)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    return df


csv_path = find_csv()
if csv_path is None:
    st.error(
        f"Couldn't find your dataset. Put '{CSV_PATH}' in the same folder as app.py, "
        "or change CSV_PATH at the top of app.py to match your file name."
    )
    st.stop()

raw = load_data(str(csv_path))
target = find_target(list(raw.columns))
if target is None:
    st.error(f"Couldn't find the price column. Your columns are: {', '.join(raw.columns)}. Set TARGET at the top of app.py.")
    st.stop()

df = raw.copy()
if not is_number(df[target]):
    # handles prices stored as text, like "250,000" or "$250"
    df[target] = pd.to_numeric(df[target].astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")
df = df.dropna().reset_index(drop=True)

features = [c for c in df.columns if c != target]
if len(df) < 5 or not features:
    st.error("The dataset has too few usable rows or columns after removing blanks.")
    st.stop()

num_cols = [c for c in features if is_number(df[c])]
cat_cols = [c for c in features if c not in num_cols]
for c in cat_cols:
    df[c] = df[c].astype(str)


@st.cache_resource
def train_model(data, target_col, cats):
    X = data.drop(columns=[target_col])
    y = data[target_col]
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), cats)],
        remainder="passthrough",
    )
    model = Pipeline([("pre", pre), ("reg", LinearRegression())])
    model.fit(X, y)
    return model


model = train_model(df, target, cat_cols)

with st.form("laptop_form"):
    inputs = {}
    left, right = st.columns(2)
    for i, col in enumerate(features):
        label = col.replace("_", " ").title()
        with (left if i % 2 == 0 else right):
            if col in cat_cols:
                inputs[col] = st.selectbox(label, sorted(df[col].unique()), key=f"in_{col}")
            elif pd.api.types.is_integer_dtype(df[col]):
                lo, hi = int(df[col].min()), int(df[col].max())
                inputs[col] = st.number_input(
                    label, min_value=lo, max_value=max(hi, lo + 1),
                    value=int(df[col].median()), step=1, key=f"in_{col}",
                )
            else:
                lo, hi = float(df[col].min()), float(df[col].max())
                inputs[col] = st.number_input(
                    label, min_value=lo, max_value=max(hi, lo + 1.0),
                    value=float(df[col].median()), key=f"in_{col}",
                )
    submitted = st.form_submit_button("Get my estimate")

if submitted:
    row = pd.DataFrame([inputs])[features]
    for c in cat_cols:
        row[c] = row[c].astype(str)
    prediction = max(float(model.predict(row)[0]), 0)
    st.markdown(
        '<div class="sticker-wrap"><div class="sticker">'
        '<div class="tag">Estimated resale price</div>'
        f'<div class="amount">{CURRENCY}{prediction:,.0f}</div>'
        f'<div class="note">Based on {len(df):,} listings</div>'
        "</div></div>",
        unsafe_allow_html=True,
    )

st.markdown('<div class="footer">Built with Python, scikit-learn and Streamlit</div>', unsafe_allow_html=True)
