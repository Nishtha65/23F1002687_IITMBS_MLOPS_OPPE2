import numpy as np
import pandas as pd
import shap

def explain_false_negatives(model, X_test, y_test, threshold=0.5, top_n=5):
    """
    Explains why heart disease cases were NOT predicted (false negatives)
    using SHAP and generates plain-English explanations.
    """

    # Predict probabilities
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    # Identify False Negatives
    fn_idx = np.where((y_test == 1) & (y_pred == 0))[0]
    X_fn = X_test.iloc[fn_idx]

    if X_fn.empty:
        print("No false negatives found.")
        return

    # SHAP Explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_fn)[1]

    # Aggregate SHAP importance
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    importance_df = pd.DataFrame({
        "feature": X_fn.columns,
        "mean_abs_shap": mean_abs_shap
    }).sort_values(by="mean_abs_shap", ascending=False)

    # Generate Plain-English Explanation
    print("\n🔍 Plain-English Explanation for Missed Heart Disease Cases:\n")

    for i, row in importance_df.head(top_n).iterrows():
        feature = row["feature"].replace("_", " ")
        print(
            f"- The model relied heavily on **{feature}**, "
            f"but its values appeared mild or non-critical, "
            f"causing the model to underestimate heart disease risk."
        )

    # Optional SHAP plot
    shap.summary_plot(shap_values, X_fn, show=True)
