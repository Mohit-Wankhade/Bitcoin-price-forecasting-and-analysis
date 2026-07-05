# Bitcoin Price Forecasting and Sentiment Analysis

This repository contains a clean portfolio version of a Bitcoin market analysis project completed during research/project work. It combines historical Bitcoin price analysis, time-series forecasting, and tweet sentiment analysis.

The project focuses on understanding market behavior using historical OHLCV data, engineered financial indicators, LSTM-based price forecasting, and polarity-based sentiment analysis of Bitcoin-related tweets.

> **Disclaimer:** This project is for educational and research purposes only. It is not financial advice and should not be used for real trading decisions.

## Project Highlights

- Exploratory data analysis on Bitcoin historical market data
- Visualization of Open, High, Low, Close, Volume, and Market Cap trends
- Feature engineering using date features, `open_close`, `low_high`, and `is_quarter_end`
- Correlation heatmap for financial indicators
- Next-day price movement classification workflow
- LSTM-based closing price forecasting
- Tweet sentiment analysis using polarity and subjectivity scores
- Clean GitHub structure with reusable source code, notebooks, sample data, and assets

## Tech Stack

- Python
- Pandas, NumPy
- Matplotlib
- Scikit-learn
- TensorFlow / Keras
- LSTM
- TextBlob
- Jupyter Notebook

## Repository Structure

```text
.
├── assets/                    # Clean project visuals
├── data/                      # Small sample datasets
├── docs/                      # Methodology and upload notes
├── notebooks/                 # Clean exploratory notebooks
├── results/                   # Metrics and result notes
├── src/crypto_market/         # Reusable Python modules
├── tests/                     # Basic tests
├── README.md
├── requirements.txt
└── config.yaml
```

## Visual Results

### Bitcoin Closing Price Trend

![Bitcoin Closing Price Trend](assets/bitcoin_price_trend.png)

### Feature Correlation Heatmap

![Feature Correlation Heatmap](assets/correlation_heatmap.png)

### LSTM Price Prediction

![LSTM Price Prediction](assets/lstm_prediction.png)

### Tweet Sentiment Distribution

![Tweet Sentiment Distribution](assets/sentiment_distribution.png)

## Methodology

### 1. Bitcoin Market Data Analysis

The historical Bitcoin dataset contains fields such as `Open`, `High`, `Low`, `Close`, `Volume`, and `Market Cap`. The project performs time-based sorting, missing value checks, and trend visualization.

### 2. Feature Engineering

The following additional features are created:

- `year`, `month`, `day`
- `open_close = Open - Close`
- `low_high = Low - High`
- `target = 1` if next-day close is higher, else `0`
- `is_quarter_end` to identify quarter-end periods

### 3. Price Movement Classification

A classification pipeline can be used to predict next-day Bitcoin price direction using engineered market features. The included source code supports standard Scikit-learn models.

### 4. LSTM Price Forecasting

An LSTM model is trained on historical closing price sequences. The closing price is scaled using `MinMaxScaler`, converted into time-window sequences, and used to predict future close prices.

### 5. Tweet Sentiment Analysis

Bitcoin-related text samples are cleaned using regular expressions. TextBlob polarity and subjectivity are calculated, and each tweet is categorized as positive, negative, or neutral.

## Installation

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux/Mac:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run EDA visualizations:

```bash
python -m src.crypto_market.visualize --input data/sample_bitcoin.csv --output assets
```

Run tweet sentiment analysis:

```bash
python -m src.crypto_market.sentiment_analysis --input data/sample_tweets.csv --output results/sentiment_results.csv
```

Train a movement classifier:

```bash
python -m src.crypto_market.train_classifier --input data/sample_bitcoin.csv --output results/classifier_metrics.json
```

Train the LSTM forecaster:

```bash
python -m src.crypto_market.train_lstm --input data/sample_bitcoin.csv --output results/lstm_metrics.json
```

## Results Summary

The project demonstrates that historical price data can capture broad market trends, but Bitcoin remains highly volatile. LSTM predictions may follow the general direction of the closing price curve, but sudden price jumps and crashes are difficult to predict using historical data alone.

## Limitations

- Bitcoin price is highly volatile and influenced by external news, regulations, macroeconomic events, and market sentiment.
- The LSTM model uses historical close prices and does not guarantee future market movement.
- TextBlob sentiment analysis is rule/lexicon-based and may not fully understand sarcasm, spam, financial slang, or multilingual tweets.
- The included tweet data is synthetic/anonymized sample data. Full raw tweets are excluded.

## Future Improvements

- Add real-time crypto price API ingestion
- Add Transformer-based sentiment analysis
- Combine sentiment score with OHLCV features
- Add MLflow experiment tracking
- Add Streamlit dashboard
- Add Docker support
- Deploy as an interactive portfolio app

## Author

**Mohit Kumar Wankhade**  
GitHub: https://github.com/Mohit-Wankhade  
LinkedIn: https://linkedin.com/in/mohit-wankhade-a9037b205
