from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data_preprocessing import add_features, get_model_features, load_bitcoin_data


def train_classifier(input_path: str | Path, output_path: str | Path) -> dict:
    df = add_features(load_bitcoin_data(input_path))
    X, y = get_model_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        results[name] = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "f1_score": round(float(f1_score(y_test, preds)), 4),
            "classification_report": classification_report(y_test, preds, output_dict=True),
        }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train next-day Bitcoin movement classifiers.")
    parser.add_argument("--input", default="data/sample_bitcoin.csv")
    parser.add_argument("--output", default="results/classifier_metrics.json")
    args = parser.parse_args()
    results = train_classifier(args.input, args.output)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
