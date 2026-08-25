import numpy as np

from Utils import build_id2label, compute_metrics, evaluate_report, splitDataset


def test_split_dataset_returns_expected_shapes():
    X = [f"text-{i}" for i in range(12)]
    y = [0, 1] * 6

    X_train, X_test, y_train, y_test = splitDataset(X, y, test_size=0.5)

    assert len(X_train) == 6
    assert len(X_test) == 6
    assert y_train.shape == (6,)
    assert y_test.shape == (6,)
    assert set(np.unique(y_train)).issubset({0, 1})
    assert set(np.unique(y_test)).issubset({0, 1})


def test_compute_metrics_returns_expected_values():
    y_true = np.array([
        [1, 0],
        [0, 1],
        [1, 0],
        [0, 1],
    ])
    y_pred = np.array([
        [0.9, 0.1],
        [0.1, 0.9],
        [0.8, 0.2],
        [0.2, 0.8],
    ])

    metrics = compute_metrics(y_true, y_pred)

    assert metrics["accuracy"] == 1.0
    assert metrics["precision_micro"] == 1.0
    assert metrics["precision_macro"] == 1.0
    assert metrics["recall_micro"] == 1.0
    assert metrics["recall_macro"] == 1.0


def test_evaluate_report_contains_classification_summary():
    y_true = np.array([
        [1, 0],
        [0, 1],
    ])
    y_pred = np.array([
        [0.9, 0.1],
        [0.1, 0.9],
    ])

    report = evaluate_report(y_true, y_pred)

    assert "分类报告:" in report
    assert "混淆矩阵:" in report


def test_build_id2label_maps_labels_in_order():
    labels = ["spam", "ham"]

    result = build_id2label(labels)

    assert result == {0: "spam", 1: "ham"}
