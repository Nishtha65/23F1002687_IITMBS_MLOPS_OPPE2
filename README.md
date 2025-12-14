Heart Disease Prediction – Explainable, Fair, and Scalable Deployment
Overview

This project implements a heart disease prediction system with the following features:

Explainable predictions using SHAP

Fairness testing with age as sensitive attribute using Fairlearn

Dockerized API deployed on GCP Kubernetes with autoscaling (max 3 pods)

Per-sample logging and observability

Performance monitoring under high concurrency using wrk

Input drift detection comparing training and generated inference data

The system is designed for production-grade healthcare applications with auditability and reproducibility in mind.

Features
1️⃣ Explainability

False negatives (patients with heart disease that were not predicted) are analyzed using SHAP.

Provides plain-English explanations of the factors causing mispredictions.

Example insights:

Mild chest pain, younger age, normal ECG, and moderate cholesterol levels lead to underestimation of risk.

2️⃣ Fairness

Age is treated as the sensitive attribute.

Bucketed into 20-year bins.

Metrics include accuracy and false-negative rates by age group.

Detects potential age-related bias in predictions.

3️⃣ Dockerized API Deployment

FastAPI backend serving predictions per sample.

Dockerized for reproducibility.

Example endpoint:

POST /predict
{
  "age": 55,
  "chol": 230,
  "trestbps": 140,
  "thalach": 150
}

4️⃣ Kubernetes + Autoscaling

Deployed on GCP GKE with HPA (max pods = 3).

Supports high concurrency workloads.

CI/CD is implemented using GitHub Actions for automated build and deployment.

5️⃣ Observability

Logs per-sample predictions with probability and latency.

Monitors pod performance under load.

Latency tracking and request timeout detection integrated.

6️⃣ Performance & Stress Testing

High concurrency (>2000 requests) tested using wrk.

Autoscaling observed and latency metrics collected.

7️⃣ Input Drift Detection

Population Stability Index (PSI) computed to detect drift between training data and generated inference data.

Alerts on severe drift for retraining.

Installation & Usage
1. Clone the repo
git clone <REPO_URL>
cd heart-disease-prediction

2. Install dependencies
pip install -r requirements.txt

3. Train model
python train_model.py

4. Run explainability & fairness analysis
python run_analysis.py

5. Build Docker image
docker build -t gcr.io/PROJECT_ID/heart-api .
docker push gcr.io/PROJECT_ID/heart-api

6. Deploy on Kubernetes
kubectl apply -f deployment.yaml
kubectl apply -f hpa.yaml

7. Load Testing
wrk -t12 -c2000 -d60s http://API_IP:8080/predict
