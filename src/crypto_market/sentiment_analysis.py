from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def clean_tweet(text: str) -> str:
    text = str(text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"@[A-Za-z0-9_]+", "", text)
    text = re.sub(r"[^A-Za-z0-9\s.,!?-]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def classify_sentiment(polarity: float, positive_threshold: float = 0.05, negative_threshold: float = -0.05) -> str:
    if polarity > positive_threshold:
        return "positive"
    if polarity < negative_threshold:
        return "negative"
    return "neutral"


def run_sentiment_analysis(input_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    try:
        from textblob import TextBlob
    except ImportError as exc:
        raise ImportError("Install textblob before running sentiment analysis.") from exc

    df = pd.read_csv(input_path)
    text_col = "tweet" if "tweet" in df.columns else "Tweet Content"
    if text_col not in df.columns:
        raise ValueError("Expected a 'tweet' or 'Tweet Content' column.")

    results = df[[text_col]].rename(columns={text_col: "tweet"}).copy()
    results["cleaned_tweet"] = results["tweet"].apply(clean_tweet)
    results["polarity"] = results["cleaned_tweet"].apply(lambda x: TextBlob(x).sentiment.polarity)
    results["subjectivity"] = results["cleaned_tweet"].apply(lambda x: TextBlob(x).sentiment.subjectivity)
    results["sentiment"] = results["polarity"].apply(classify_sentiment)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sentiment analysis on Bitcoin-related tweets.")
    parser.add_argument("--input", default="data/sample_tweets.csv")
    parser.add_argument("--output", default="results/sentiment_results.csv")
    args = parser.parse_args()
    results = run_sentiment_analysis(args.input, args.output)
    print(results["sentiment"].value_counts())


if __name__ == "__main__":
    main()
