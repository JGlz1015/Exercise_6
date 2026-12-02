from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_pipeline.joblib"

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")


@st.cache_resource
def load_model():
    """Load the instructor-provided trained model bundle."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Model file missing. Place model_pipeline.joblib in the same "
            "folder as app.py."
        )

    bundle = joblib.load(MODEL_PATH)

    if not isinstance(bundle, dict):
        raise ValueError("The model bundle must be a dictionary.")

    if "pipeline" not in bundle or "metrics" not in bundle:
        raise ValueError(
            "The model bundle must contain 'pipeline' and 'metrics'."
        )

    return bundle


try:
    bundle = load_model()
except (FileNotFoundError, ValueError, OSError, EOFError) as exc:
    st.error(f"Unable to load the model: {exc}")
    st.stop()

pipeline = bundle["pipeline"]
metrics = bundle["metrics"]

required_metrics = {"accuracy", "f1", "validation_rows"}
if not isinstance(metrics, dict) or not required_metrics.issubset(metrics):
    st.error("The model bundle is missing required validation metrics.")
    st.stop()

st.title("Titanic Survival Predictor")
st.caption(
    "Educational demo using historical Titanic data. "
    "Predictions are estimates, not definitive outcomes."
)

st.sidebar.header("Held-out validation")
st.sidebar.metric("Accuracy", f"{metrics['accuracy']:.1%}")
st.sidebar.metric("F1 score", f"{metrics['f1']:.3f}")
st.sidebar.caption(f"Validation rows: {metrics['validation_rows']}")

with st.form("passenger"):
    left, right = st.columns(2)

    with left:
        pclass = st.selectbox("Passenger class", [1, 2, 3])
        age = st.number_input(
            "Age (years)", min_value=0.0, max_value=100.0, value=28.0
        )
        fare = st.number_input(
            "Ticket fare (£, historical)",
            min_value=0.0,
            max_value=600.0,
            value=75.0,
        )

    with right:
        sex = st.selectbox("Sex (as recorded in dataset)", ["female", "male"])
        sibsp = st.number_input(
            "Siblings / spouses aboard",
            min_value=0,
            max_value=10,
            value=1,
            step=1,
        )
        port = st.selectbox(
            "Port of embarkation",
            ["Southampton", "Cherbourg", "Queenstown"],
        )

    submitted = st.form_submit_button("Predict survival")

if submitted:
    port_code = {
        "Southampton": "S",
        "Cherbourg": "C",
        "Queenstown": "Q",
    }[port]

    raw = pd.DataFrame(
        [{
            "Pclass": pclass,
            "Sex": sex,
            "Age": age,
            "SibSp": sibsp,
            "Fare": fare,
            "Embarked": port_code,
        }]
    )

    try:
        prediction = int(pipeline.predict(raw)[0])

        if not hasattr(pipeline, "predict_proba"):
            raise ValueError("The trained pipeline does not support predict_proba.")

        classes = list(pipeline.classes_)
        if 1 not in classes:
            raise ValueError("The trained model does not contain survival class 1.")

        survival_index = classes.index(1)
        probability = float(
            pipeline.predict_proba(raw)[0, survival_index]
        )
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        st.error(f"Unable to generate a prediction: {exc}")
        st.stop()

    st.subheader("Prediction result")
    st.write(
        "Predicted outcome:",
        "Survived" if prediction == 1 else "Did not survive",
    )
    st.metric("Estimated probability of survival", f"{probability:.1%}")
