from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from .data_preprocessing import add_features, load_bitcoin_data


def save_visualizations(input_path: str | Path, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_bitcoin_data(input_path)

    plt.figure(figsize=(12, 5))
    plt.plot(df["Start"], df["Close"])
    plt.title("Bitcoin Closing Price Trend")
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.tight_layout()
    plt.savefig(output_dir / "bitcoin_price_trend.png", dpi=180)
    plt.close()

    df_features = add_features(df)
    annual = df_features.groupby("year", as_index=False)["Close"].mean()
    plt.figure(figsize=(8, 5))
    plt.bar(annual["year"].astype(str), annual["Close"])
    plt.title("Average Bitcoin Close Price by Year")
    plt.xlabel("Year")
    plt.ylabel("Average Close Price")
    plt.tight_layout()
    plt.savefig(output_dir / "close_price_by_year.png", dpi=180)
    plt.close()

    cols = [
        "Open", "High", "Low", "Close", "Volume", "Market Cap", "year", "month",
        "day", "open_close", "low_high", "target", "is_quarter_end"
    ]
    corr = df_features[cols].corr(numeric_only=True)
    plt.figure(figsize=(9, 7))
    im = plt.imshow(corr, aspect="auto")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(len(cols)), cols, rotation=90)
    plt.yticks(range(len(cols)), cols)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Bitcoin EDA visualizations.")
    parser.add_argument("--input", default="data/sample_bitcoin.csv")
    parser.add_argument("--output", default="assets")
    args = parser.parse_args()
    save_visualizations(args.input, args.output)


if __name__ == "__main__":
    main()
