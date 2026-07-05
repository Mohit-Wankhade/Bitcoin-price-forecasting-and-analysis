# Methodology

This project combines three components: Bitcoin market data analysis, LSTM-based price forecasting, and Bitcoin tweet sentiment analysis.

## Bitcoin Data Analysis

The market dataset includes historical Open, High, Low, Close, Volume, and Market Cap values. The data is converted into time-series format using the `Start` date column, sorted chronologically, and used for visualization.

## Feature Engineering

The following features are generated:

- Date features: `year`, `month`, `day`
- Price spread features: `open_close`, `low_high`
- Binary quarter feature: `is_quarter_end`
- Target label: next-day price movement

## Price Movement Classification

The classification task predicts whether the next closing price is higher than the current closing price. This is a binary classification task useful for learning financial ML workflows.

## LSTM Forecasting

The LSTM module uses closing prices, scales them using MinMaxScaler, creates rolling time-window sequences, and trains a neural network for close-price forecasting.

## Sentiment Analysis

Tweet text is cleaned using regular expressions. TextBlob is used to calculate polarity and subjectivity, and tweets are assigned positive, negative, or neutral labels.

## Important Note

The project is educational. Cryptocurrency markets are volatile and cannot be reliably predicted using only historical prices or simple sentiment methods.
