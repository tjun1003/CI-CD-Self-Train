"""
纯逻辑工具函数模块。

刻意不依赖 keras / simpletransformers / sentence-transformers 等重型库，
这样 CI 中的单元测试可以在几秒内跑完，不需要下载任何预训练模型。
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


def splitDataset(X, y, test_size: float = 0.30):
    """拆分数据集为训练集和测试集"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=True, stratify=y
    )
    return X_train, X_test, np.array(y_train), np.array(y_test)


def compute_metrics(y_true, y_pred) -> dict:
    """给定独热编码的真实标签和预测概率，计算核心评估指标"""
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred[np.isnan(y_pred)] = 0

    y_p = np.argmax(y_pred, axis=1)
    y_t = np.argmax(np.asarray(y_true), axis=1)

    return {
        "accuracy": accuracy_score(y_t, y_p),
        "precision_micro": precision_score(y_t, y_p, average="micro", zero_division=0),
        "precision_macro": precision_score(y_t, y_p, average="macro", zero_division=0),
        "recall_micro": recall_score(y_t, y_p, average="micro", zero_division=0),
        "recall_macro": recall_score(y_t, y_p, average="macro", zero_division=0),
    }


def evaluate_report(y_true, y_pred) -> str:
    """生成分类报告 + 混淆矩阵的文本，用于日志打印"""
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred[np.isnan(y_pred)] = 0
    y_p = np.argmax(y_pred, axis=1)
    y_t = np.argmax(np.asarray(y_true), axis=1)
    report = classification_report(y_t, y_p, zero_division=0)
    matrix = confusion_matrix(y_t, y_p)
    return f"分类报告:\n{report}\n混淆矩阵:\n{matrix}"


def build_id2label(labels) -> dict:
    """把唯一标签数组映射为 {id: label} 字典"""
    return {idx: label for idx, label in enumerate(labels)}
