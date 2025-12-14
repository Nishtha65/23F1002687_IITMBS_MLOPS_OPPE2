from fastapi import FastAPI
import joblib
import pandas as pd
import time
import logging
from sample import generate_data

app = FastAPI()
model = joblib.load("model.pkl")

logging.basicConfig(level=logging.INFO)

@app.post("/predict")
def predict(data: dict):
    start = time.time()
    df = generate_data(10)
    prob = model.predict_proba(df)[0][1]
    pred = int(prob >= 0.5)
    latency = time.time() - start
    logging.info(f"prediction={pred}, prob={prob}, latency={latency}")

    return {
        "prediction": pred,
        "probability": prob,
        "latency_sec": latency
    }
