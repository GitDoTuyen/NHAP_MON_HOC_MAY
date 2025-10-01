"""
Huấn luyện mô hình phát hiện tin giả với TF-IDF + Logistic Regression.
Các bước:
1) Đọc & hợp nhất dữ liệu từ data/fake.csv và data/real.csv
2) EDA cơ bản: thống kê, biểu đồ phân phối nhãn, histogram độ dài văn bản, top subject
3) Tiền xử lý (gộp title+text -> content, làm sạch, tách từ, bỏ stopwords)
4) Vector hoá TF-IDF (ngram 1-2, max_features=20000, min_df=5, max_df=0.9)
5) Pipeline: TF-IDF + LogisticRegression(class_weight='balanced') với GridSearchCV
6) Đánh giá: Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC
7) Lưu model tốt nhất: models/logreg_tfidf_pipeline.joblib, lưu dữ liệu sạch
"""

from __future__ import annotations

import os
import warnings
from typing import Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay,
    classification_report,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from preprocessing import preprocess_to_string, preprocess_text

warnings.filterwarnings("ignore", category=UserWarning)

# Đường dẫn
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = MODELS_DIR

FAKE_PATH = os.path.join(DATA_DIR, "fake.csv")
REAL_PATH = os.path.join(DATA_DIR, "real.csv")
PROCESSED_CSV = os.path.join(PROCESSED_DIR, "news_clean.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "logreg_tfidf_pipeline.joblib")


def ensure_dirs() -> None:
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)


def read_and_merge() -> pd.DataFrame:
    """Đọc fake.csv (label=0) và real.csv (label=1), loại bỏ thiếu title/text, xáo trộn."""
    fake = pd.read_csv(FAKE_PATH)
    real = pd.read_csv(REAL_PATH)

    fake["label"] = 0
    real["label"] = 1

    df = pd.concat([fake, real], ignore_index=True)

    df = df.dropna(subset=["title", "text"]).copy()

    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df


def eda(df: pd.DataFrame) -> None:
    """In thống kê và vẽ biểu đồ cơ bản."""
    print("Số lượng bản ghi:", len(df))
    print("Số lượng tin giả (label=0):", (df["label"] == 0).sum())
    print("Số lượng tin thật (label=1):", (df["label"] == 1).sum())

    plt.figure(figsize=(5, 4))
    sns.countplot(x="label", hue="label", data=df, palette="viridis", legend=False)
    plt.title("Phân phối nhãn (0=fake, 1=real)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "label_distribution.png"))
    plt.close()

    text_lengths = df["text"].astype(str).apply(lambda s: len(s.split()))
    print("Độ dài trung bình của text (số từ):", text_lengths.mean())

    plt.figure(figsize=(6, 4))
    sns.histplot(text_lengths, bins=50, kde=False, color="#4C72B0")
    plt.title("Histogram độ dài văn bản (số từ)")
    plt.xlabel("Số từ")
    plt.ylabel("Số bài")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "text_length_hist.png"))
    plt.close()

    if "subject" in df.columns:
        top_subjects = df["subject"].astype(str).value_counts().head(10)
        print("Top 10 subject phổ biến:\n", top_subjects)


def custom_tokenizer(s):
    return preprocess_text(s)

def build_pipeline() -> Pipeline:
    tfidf = TfidfVectorizer(
        tokenizer=custom_tokenizer,
        token_pattern=None,
        ngram_range=(1, 2),
        max_features=20000,
        min_df=5,
        max_df=0.9,
        lowercase=False,
    )

    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=5000,
    )

    pipe = Pipeline([
        ("tfidf", tfidf),
        ("clf", clf),
    ])
    return pipe


def train_and_evaluate(df: pd.DataFrame):
    df = df.copy()
    df["content"] = (df["title"].astype(str) + " \n " + df["text"].astype(str)).str.strip()

    df_processed = df.copy()
    df_processed["content_clean"] = df_processed["content"].astype(str).apply(preprocess_to_string)
    ensure_dirs()
    df_processed.to_csv(PROCESSED_CSV, index=False)

    X = df["content"].astype(str).values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = build_pipeline()

    param_grid = {
        "clf__C": [0.01, 0.1, 1, 10],
        "clf__solver": ["liblinear", "saga"],
    }

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="f1",
        cv=5,
        n_jobs=-1,
        verbose=1,
    )

    grid.fit(X_train, y_train)

    best_model: Pipeline = grid.best_estimator_

    print("Best params:", grid.best_params_)

    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary")
    roc_auc = roc_auc_score(y_test, y_proba)

    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print("\nClassification report:\n", classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"))
    plt.close()

    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "roc_curve.png"))
    plt.close()

    tfidf: TfidfVectorizer = best_model.named_steps["tfidf"]
    clf: LogisticRegression = best_model.named_steps["clf"]

    feature_names = np.array(tfidf.get_feature_names_out())
    coef = clf.coef_[0]

    top_pos_idx = np.argsort(coef)[-20:][::-1]
    top_neg_idx = np.argsort(coef)[:20]

    top_real = list(zip(feature_names[top_pos_idx], coef[top_pos_idx]))
    top_fake = list(zip(feature_names[top_neg_idx], coef[top_neg_idx]))

    print("Top 20 từ quan trọng cho REAL (label=1):")
    for w, c in top_real:
        print(f"  {w}: {c:.4f}")
    print("Top 20 từ quan trọng cho FAKE (label=0):")
    for w, c in top_fake:
        print(f"  {w}: {c:.4f}")

    metrics = {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "best_params": grid.best_params_,
    }

    return best_model, metrics


def save_model(model: Pipeline) -> None:
    ensure_dirs()
    joblib.dump(model, MODEL_PATH)
    print(f"Đã lưu mô hình vào: {MODEL_PATH}")


def main() -> None:
    ensure_dirs()
    df = read_and_merge()
    eda(df)
    model, _ = train_and_evaluate(df)
    save_model(model)


if __name__ == "__main__":
    main()
