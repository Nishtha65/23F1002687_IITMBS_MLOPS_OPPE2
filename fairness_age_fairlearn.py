import numpy as np
from fairlearn.metrics import MetricFrame, false_negative_rate


def _to_binary(y):
    """
    Converts common string/boolean labels to binary
    Disease present = 1
    No disease = 0
    """
    y = np.array(y)

    if y.dtype.kind in {"U", "S", "O"}:
        y = np.char.lower(y.astype(str))
        y = np.where(
            np.isin(y, ["yes", "1", "true", "disease", "positive"]),
            1,
            0
        )
    else:
        y = y.astype(int)

    return y


def fairness_test_age(y_true, y_pred, age_values):
    """
    Computes False Negative Rate (FNR) across age groups
    """

    y_true = _to_binary(y_true)
    y_pred = _to_binary(y_pred)
    age_values = np.array(age_values)

    # Age bins
    age_groups = np.digitize(
        age_values,
        bins=[40, 55, 65],
        right=True
    )

    age_labels = np.array(["<40", "40–55", "55–65", "65+"])[age_groups]

    metric_frame = MetricFrame(
        metrics={
            "False Negative Rate": lambda yt, yp: false_negative_rate(
                yt, yp, pos_label=1
            )
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=age_labels
    )

    print("\n📊 Fairness Analysis by Age Group")
    print(metric_frame.by_group)

    return metric_frame
