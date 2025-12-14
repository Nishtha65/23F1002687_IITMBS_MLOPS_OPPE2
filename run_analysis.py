import joblib
from explain_false_negatives import explain_false_negatives
from fairness_age_fairlearn import fairness_test_age


def main():
    # Load artifacts
    model = joblib.load(open("model.pkl", "rb"))
    X_test = joblib.load(open("X_test.pkl", "rb"))
    y_test = joblib.load(open("y_test.pkl", "rb"))

    # Predictions
    y_pred = model.predict(X_test)

    # 1️⃣ Explain false negatives
    explain_false_negatives(
        model=model,
        X_test=X_test,
        y_test=y_test
    )

    # 2️⃣ Fairness across age
    if "age" not in X_test.columns:
        raise ValueError("Column 'age' not found in X_test")

    fairness_test_age(
        y_true=y_test,
        y_pred=y_pred,
        age_values=X_test["age"]
    )


if __name__ == "__main__":
    main()

