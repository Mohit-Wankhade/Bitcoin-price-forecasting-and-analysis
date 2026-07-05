from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

from .data_preprocessing import load_bitcoin_data


def create_sequences(data: np.ndarray, sequence_length: int) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(sequence_length, len(data)):
        X.append(data[i - sequence_length:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)


def train_lstm(input_path: str | Path, output_path: str | Path, sequence_length: int = 30, epochs: int = 20) -> dict:
    try:
        import tensorflow as tf
        from keras.layers import LSTM, Dense, Dropout
        from keras.models import Sequential
    except ImportError as exc:
        raise ImportError("Install TensorFlow/Keras before running LSTM training.") from exc

    tf.random.set_seed(42)
    df = load_bitcoin_data(input_path)
    close_prices = df[["Close"]].values

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(close_prices)

    train_size = int(len(scaled) * 0.80)
    train_data = scaled[:train_size]
    test_data = scaled[train_size - sequence_length:]

    X_train, y_train = create_sequences(train_data, sequence_length)
    X_test, y_test = create_sequences(test_data, sequence_length)

    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(sequence_length, 1)),
        Dropout(0.2),
        LSTM(32),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    history = model.fit(X_train, y_train, epochs=epochs, batch_size=16, verbose=0)

    predictions = model.predict(X_test, verbose=0)
    y_test_original = scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
    pred_original = scaler.inverse_transform(predictions).ravel()

    rmse = float(np.sqrt(mean_squared_error(y_test_original, pred_original)))
    mae = float(mean_absolute_error(y_test_original, pred_original))

    metrics = {
        "sequence_length": sequence_length,
        "epochs": epochs,
        "train_loss_final": float(history.history["loss"][-1]),
        "test_rmse": round(rmse, 4),
        "test_mae": round(mae, 4),
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an LSTM model for Bitcoin close price forecasting.")
    parser.add_argument("--input", default="data/sample_bitcoin.csv")
    parser.add_argument("--output", default="results/lstm_metrics.json")
    parser.add_argument("--sequence-length", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    metrics = train_lstm(args.input, args.output, args.sequence_length, args.epochs)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
