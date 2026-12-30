import pandas as pd
import joblib
import streamlit as st

st.set_page_config(page_title="Wine Quality Predictor", page_icon="🍷", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("wine_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("winequality-red.csv", sep=";").drop_duplicates()


model = load_model()
df = load_data()
features = [c for c in df.columns if c != "quality"]

st.title("🍷 Wine Quality Predictor")
tab1, tab2, tab3 = st.tabs(["Predict", "Bulk prediction", "Model insights"])

with tab1:
    st.sidebar.header("Wine measurements")
    values = {}
    for name in features:
        low, high = float(df[name].min()), float(df[name].max())
        step = 0.0001 if name == "density" else 0.001 if name == "chlorides" else 0.01
        values[name] = st.sidebar.slider(
            name, low, high, float(df[name].median()), step=step,
            format="%.4f" if name == "density" else "%.3f")

    sample = pd.DataFrame([values])
    good = model.predict(sample)[0] == 1
    score = model.decision_function(sample)[0]

    if good:
        st.success("Predicted: GOOD wine (quality 7 or higher)")
    else:
        st.warning("Predicted: NOT good (quality below 7)")
    st.metric("Model score", f"{score:+.2f}")
    st.caption("Above 0 means good. Further from 0 means further from the dividing line. "
               "This is not a probability.")

    st.subheader("Your wine compared with the data")
    comparison = pd.DataFrame({
        "Your wine": sample.iloc[0],
        "Average good wine": df[df["quality"] >= 7][features].mean(),
        "Average other wine": df[df["quality"] < 7][features].mean(),
    })
    st.dataframe(comparison.style.format("{:.3f}"))

with tab2:
    st.write("Upload a CSV with these columns: " + ", ".join(features))
    st.download_button("Download a sample file", df[features].head(10).to_csv(index=False),
                       "sample_wines.csv", "text/csv")
    file = st.file_uploader("Choose a CSV file", type="csv")
    if file:
        try:
            batch = pd.read_csv(file, sep=None, engine="python")
            batch["prediction"] = ["good" if p == 1 else "not good"
                                   for p in model.predict(batch[features])]
        except (KeyError, ValueError) as error:
            st.error(f"Could not use this file. Check the column names and values. Details: {error}")
        else:
            st.write(batch["prediction"].value_counts())
            st.dataframe(batch)
            st.download_button("Download results", batch.to_csv(index=False),
                               "predictions.csv", "text/csv")

with tab3:
    a, b, c = st.columns(3)
    a.metric("Accuracy", "80.5%")
    b.metric("Recall (good wine)", "78%")
    c.metric("Precision (good wine)", "39%")
    st.info("Always guessing 'not good' gives 86.4% accuracy but finds no good wines. "
            "Many wines this model calls good are not actually good.")
    for image in ["chart1_quality.png", "chart2_correlation.png",
                  "chart3_confusion.png", "chart4_importance.png"]:
        st.image(image)
