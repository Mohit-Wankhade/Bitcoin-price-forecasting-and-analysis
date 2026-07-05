from pathlib import Path

from src.crypto_market.data_preprocessing import add_features, load_bitcoin_data


def test_load_and_features():
    data_path = Path(__file__).resolve().parents[1] / "data" / "sample_bitcoin.csv"
    df = load_bitcoin_data(data_path)
    featured = add_features(df)
    assert "target" in featured.columns
    assert "open_close" in featured.columns
    assert len(featured) > 0
