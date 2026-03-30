"""Quick connectivity test — run this before anything else."""

from data.fetcher import fetch_market_data


test_tickers = ["AAPL", "SPY", "GC=F", "BTC-USD", "^GSPC"]

for ticker in test_tickers:
    try:
        df = fetch_market_data(ticker, period="1y", cache_dir=None)
        last_price = df["Close"].iloc[-1]
        print(f"✅ {ticker:12s} | {len(df):4d} rows | Last close: {last_price:.2f}")
    except Exception as e:
        print(f"❌ {ticker:12s} | FAILED: {e}")

