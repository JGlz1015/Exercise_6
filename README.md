# Titanic Survival Predictor

A Streamlit application that uses a trained machine-learning pipeline to estimate
survival probability for a hypothetical Titanic passenger. This is an educational
demonstration using historical data.

## Run locally

1. Keep `app.py`, `model_pipeline.joblib`, and `requirements.txt` in this folder.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the app:

   ```bash
   streamlit run app.py
   ```

## Deploy

Upload the project files to GitHub, then create an app in Streamlit Community Cloud.
Select your repository, the `main` branch, and `app.py` as the main file.

Only publish the instructor-provided model file if you have permission to redistribute it.
Joblib files should only be loaded from trusted sources.
