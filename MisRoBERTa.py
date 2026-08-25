"""
MisRoBAERTa 混合神经网络模型训练脚本

这是 CD（训练/发布）流水线的入口，不在 CI 中运行。
纯逻辑（数据拆分、指标计算）已拆到 misroberta/utils.py，便于单测。
"""
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import json
import pickle
import random as rnd
import sys
import time

import numpy as np
import pandas as pd
from keras.callbacks import EarlyStopping
from keras.layers import (
    LSTM,
    Bidirectional,
    Concatenate,
    Conv1D,
    Dense,
    Flatten,
    Input,
    MaxPooling1D,
    Reshape,
)
from keras.models import Model
from keras.utils import to_categorical
from sentence_transformers import SentenceTransformer
from simpletransformers.language_representation import RepresentationModel

from Utils import (
    build_id2label,
    compute_metrics,
    evaluate_report,
    splitDataset,
)

CONFIG = {
    "epochs_n": 100,
    "filters": 64,
    "units": 128,
    "dropout_rate": 0.2,
    "recurrent_dropout_rate": 0.2,
    "batch_size": 1000,
    "patience": 20,
    "test_size": 0.30,
}
CONFIG["no_attributes"] = CONFIG["units"] * 2
CONFIG["kernel_size"] = int(CONFIG["no_attributes"] / 2)

BART_EMBEDDING_DIM = 1024
ROBERTA_EMBEDDING_DIM = 768


def get_bart_encoding(X_train, X_test):
    model = SentenceTransformer("facebook/bart-large")
    X_train_enc = model.encode(X_train, show_progress_bar=True)
    X_test_enc = model.encode(X_test, show_progress_bar=True)
    X_train_enc = X_train_enc.reshape((X_train_enc.shape[0], 1, X_train_enc.shape[1]))
    X_test_enc = X_test_enc.reshape((X_test_enc.shape[0], 1, X_test_enc.shape[1]))
    return X_train_enc, X_test_enc


def get_roberta_encoding(X_train, X_test, use_cuda=False):
    model = RepresentationModel(model_type="roberta", model_name="roberta-base", use_cuda=use_cuda)
    X_train_enc = model.encode_sentences(X_train, combine_strategy="mean")
    X_test_enc = model.encode_sentences(X_test, combine_strategy="mean")
    X_train_enc = X_train_enc.reshape((X_train_enc.shape[0], 1, X_train_enc.shape[1]))
    X_test_enc = X_test_enc.reshape((X_test_enc.shape[0], 1, X_test_enc.shape[1]))
    return X_train_enc, X_test_enc


def build_model(num_classes: int) -> Model:
    def lstm_stack(x, prefix):
        for i in range(3):
            x = Bidirectional(
                LSTM(
                    units=CONFIG["units"],
                    dropout=CONFIG["dropout_rate"],
                    recurrent_dropout=CONFIG["recurrent_dropout_rate"],
                    return_sequences=True,
                ),
                name=f"{prefix}_BiLSTM_{i+1}",
            )(x)
        return x

    input_bart = Input(shape=(1, BART_EMBEDDING_DIM), name="BART_Input")
    branch_bart = lstm_stack(input_bart, "BART")
    branch_bart = Reshape((CONFIG["no_attributes"], 1), name="BART_Reshape_1")(branch_bart)
    branch_bart = Conv1D(filters=CONFIG["filters"], kernel_size=CONFIG["kernel_size"], activation="relu", name="BART_CNN_1")(branch_bart)
    branch_bart = MaxPooling1D(name="BART_MaxPooling_1")(branch_bart)
    branch_bart = Flatten(name="BART_Flatten_1")(branch_bart)

    input_roberta = Input(shape=(1, ROBERTA_EMBEDDING_DIM), name="RoBERTa_Input")
    branch_roberta = lstm_stack(input_roberta, "RoBERTa")
    branch_roberta = Reshape((CONFIG["no_attributes"], 1), name="RoBERTa_Reshape_1")(branch_roberta)
    branch_roberta = Conv1D(filters=CONFIG["filters"], kernel_size=CONFIG["kernel_size"], activation="relu", name="RoBERTa_CNN_1")(branch_roberta)
    branch_roberta = MaxPooling1D(name="RoBERTa_MaxPooling_1")(branch_roberta)
    branch_roberta = Flatten(name="RoBERTa_Flatten_1")(branch_roberta)

    combined = Concatenate(name="Model_Concat")([branch_bart, branch_roberta])
    combined = Reshape((1, combined.shape[1]), name="COMB_Reshape_1")(combined)
    combined = lstm_stack(combined, "COMB")
    combined = Reshape((CONFIG["no_attributes"], 1), name="COMB_Reshape_2")(combined)
    combined = Conv1D(filters=CONFIG["filters"], kernel_size=CONFIG["kernel_size"], activation="relu", name="COMB_CNN_1")(combined)
    combined = MaxPooling1D(name="COMB_MaxPooling_1")(combined)
    combined = Flatten(name="COMB_Flatten_1")(combined)
    output = Dense(units=num_classes, activation="softmax", name="Model_Output")(combined)

    model = Model(inputs=[input_bart, input_roberta], outputs=output, name="BART-RoBERTa-BiLSTM-CNN")
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def save_model_and_results(model, id2label, config, metrics_history, save_dir="saved_models"):
    os.makedirs(save_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    model_path = os.path.join(save_dir, f"model_{timestamp}.h5")
    model.save(model_path)

    label_path = os.path.join(save_dir, f"id2label_{timestamp}.pkl")
    with open(label_path, "wb") as f:
        pickle.dump(id2label, f)

    config_path = os.path.join(save_dir, f"config_{timestamp}.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    metrics_path = os.path.join(save_dir, f"metrics_{timestamp}.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_history, f, indent=4, ensure_ascii=False)

    print(f"模型: {model_path}\n标签映射: {label_path}\n配置: {config_path}\n指标: {metrics_path}")
    return model_path, label_path, config_path, metrics_path


def main():
    if len(sys.argv) != 4:
        print("使用方法: python train.py <数据文件.csv> <是否使用CUDA:0/1> <迭代次数>")
        sys.exit(1)

    data_path, use_cuda_flag, num_iter = sys.argv[1], bool(int(sys.argv[2])), int(sys.argv[3])

    dataset = pd.read_csv(data_path, encoding="utf-8")
    labels = dataset["label"].unique()
    id2label = build_id2label(labels)
    label2id = {v: k for k, v in id2label.items()}
    dataset["label"] = dataset["label"].map(label2id)

    X = dataset["content"].astype(str).to_list()
    y = dataset["label"].astype(int).to_list()
    num_classes = len(labels)

    model = build_model(num_classes)
    print(model.summary())

    metrics_history = []
    last = {}

    for idx in range(num_iter):
        start = time.time()
        print(f"===== 第 {idx + 1}/{num_iter} 次迭代 =====")

        X_train, X_test, y_train, y_test = splitDataset(X, y, CONFIG["test_size"])
        y_vec_train = to_categorical(y_train, num_classes=num_classes)
        y_vec_test = to_categorical(y_test, num_classes=num_classes)

        x_train_bart, x_test_bart = get_bart_encoding(X_train, X_test)
        x_train_roberta, x_test_roberta = get_roberta_encoding(X_train, X_test, use_cuda_flag)

        es = EarlyStopping(monitor="val_loss", mode="min", verbose=1, patience=CONFIG["patience"])
        model.fit(
            x=[x_train_bart, x_train_roberta],
            y=y_vec_train,
            epochs=CONFIG["epochs_n"],
            verbose=True,
            validation_data=([x_test_bart, x_test_roberta], y_vec_test),
            batch_size=CONFIG["batch_size"],
            callbacks=[es],
        )

        y_pred = model.predict([x_test_bart, x_test_roberta], verbose=False)
        metrics = compute_metrics(y_vec_test, y_pred)
        metrics["iteration"] = idx + 1
        metrics["execution_time_sec"] = time.time() - start
        metrics_history.append(metrics)
        print(evaluate_report(y_vec_test, y_pred))
        print(f"第 {idx + 1} 次迭代耗时: {metrics['execution_time_sec']:.2f} 秒")

        last = {"X_test": X_test, "y_test": y_test, "y_pred": y_pred}

    accs = [m["accuracy"] for m in metrics_history]
    print(f"平均准确率: {np.mean(accs):.4f} ± {np.std(accs):.4f}")

    if last:
        random_indices = rnd.sample(range(len(last["X_test"])), min(5, len(last["X_test"])))
        y_pred_labels = np.argmax(last["y_pred"], axis=1)
        for i in random_indices:
            print(f"文本: {last['X_test'][i][:100]}... | 真实: {id2label[last['y_test'][i]]} | 预测: {id2label[y_pred_labels[i]]}")

    save_model_and_results(model, id2label, CONFIG, metrics_history)


if __name__ == "__main__":
    main()

## TRY