import joblib
import pandas as pd
import streamlit as st
from main import OUT, main
from src.data_loader import load_data
from src.generate_data import FEATURES, TARGET, TASK
from src.model import predict

TITLE = "Enterprise RAG Chatbot with Evaluation"
st.set_page_config(page_title=TITLE, layout="wide")
st.title(TITLE)
st.caption("Tabular ML prototype trained on synthetic data.")
if not (OUT / "best_model.pkl").exists():
    main()
df = load_data()
board = pd.read_csv(OUT / "leaderboard.csv")
results = pd.read_csv(OUT / "results.csv")
model = joblib.load(OUT / "best_model.pkl")

a, b, c = st.columns(3)
a.metric("Records", len(df))
b.metric("Best model", board.model[0])
metric = "f1" if TASK == "c" else "r2"
c.metric("Test " + metric.upper(), f"{board[metric][0]:.3f}")

st.subheader("Make a prediction")
with st.form("predict"):
    values = {}
    for n, (lo, hi, _) in FEATURES.items():
        kind = int if isinstance(lo, int) and isinstance(hi, int) else float
        values[n] = st.slider(n.replace("_", " ").capitalize(), kind(lo), kind(hi), kind((lo + hi) / 2))
    if st.form_submit_button("Predict"):
        value, prob = predict(model, values)
        label = TARGET.replace("_", " ")
        if TASK == "c":
            st.success(f"{label}: {'yes' if value else 'no'} (probability {prob:.0%})")
        else:
            st.success(f"{label}: {value:.2f}")

st.subheader("Analytics")
left, right = st.columns(2)
left.write("Target distribution")
left.bar_chart(df[TARGET].value_counts(bins=None if TASK == "c" else 10, sort=False).rename(index=str))
right.write("Correlation with target")
right.bar_chart(df.corr()[TARGET].drop(TARGET))

st.subheader("Model comparison")
st.dataframe(board, hide_index=True)
st.subheader("Test results")
st.dataframe(results)
st.download_button("Download results", results.to_csv(index=False), "results.csv", "text/csv")
