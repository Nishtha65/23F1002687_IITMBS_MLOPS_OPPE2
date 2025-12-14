# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import logging
import joblib
from sample_data import generate_data

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

app = FastAPI(title="Heart Disease Prediction API")

# Load your trained model
model = joblib.load("model.pkl")  # Replace with your real model path

# Define input schema for single sample
class HeartSample(BaseModel):
    age: int
    chol: int
    trestbps: int
    thalach: int

@app.post("/predict")
def predict(sample: HeartSample):
    # Convert sample to DataFrame
    df = pd.DataFrame([sample.dict()])
    logging.info(f"Received sample: {df.to_dict(orient='records')}")
    
    # Make prediction
    try:
        pred = model.predict(df)[0]
        logging.info(f"Prediction: {pred}")
        return {"prediction": int(pred)}
    except Exception as e:
        logging.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/batch-sample")
def batch_sample(n: int = 100):
    df = generate_data(n)
    logging.info(f"Generated batch of {n} samples")
    return df.to_dict(orient="records")
