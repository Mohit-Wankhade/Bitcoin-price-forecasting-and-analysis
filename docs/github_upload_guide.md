# GitHub Upload Guide

## Recommended Repository Name

```text
bitcoin-price-forecasting-sentiment-analysis
```

## Upload Commands

```bash
git init
git branch -M main
git add .
git commit -m "Initial commit: bitcoin price forecasting and sentiment analysis"
git remote add origin https://github.com/Mohit-Wankhade/bitcoin-price-forecasting-sentiment-analysis.git
git push -u origin main
```

## Before Pushing

Run:

```bash
git status
```

Make sure these files are not staged:

```text
tweets.csv
tweets-1.csv
large raw datasets
model weights
.env
unnecessary PDF exports
```

Keep the repository clean with source code, notebooks, small sample datasets, and selected visuals only.
