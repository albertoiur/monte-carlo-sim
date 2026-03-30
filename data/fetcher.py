from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from datetime import timedelta
from typing import Literal, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from urllib3 import disable_warnings

from config import AppConfig, DataFetchError, InsufficientDataError


logger = logging.getLogger("monte_carlo_sim")

Timeframe = Literal["1d", "1wk", "1mo"]


@dataclass(frozen=True)
class FetchResult:
    """Objeto de transferência de dados para `fetch_ohlcv`."""

    ticker: str
    df: pd.DataFrame
    period: str
    interval: str


def _make_session(config: AppConfig) -> requests.Session:
    """
    Create a requests Session with browser-like headers.
    Fixes the most common yfinance 401/403/429 errors.
    """
    # Ajuste opcional para proxies corporativos.
    http_proxy = os.getenv("HTTP_PROXY") or os.getenv("MCS_HTTP_PROXY")
    https_proxy = os.getenv("HTTPS_PROXY") or os.getenv("MCS_HTTPS_PROXY")
    disable_ssl_verify = os.getenv("MCS_DISABLE_SSL_VERIFY", "").lower() in {"1", "true", "yes"}

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "Connection": "keep-alive",
        }
    )

    if http_proxy or https_proxy:
        session.proxies.update(
            {
                "http": http_proxy,
                "https": https_proxy,
            }
        )

    if disable_ssl_verify:
        # Último recurso para ambientes com inspeção TLS/proxy.
        session.verify = False
        disable_warnings()

    return session


def _clean_dataframe(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Normalize the DataFrame regardless of yfinance version.
    Handles both single-ticker and multi-ticker column formats.
    Returns DataFrame with columns: Open, High, Low, Close, Volume, log_return.
    """
    if df is None or df.empty:
        raise ValueError(f"Empty DataFrame received for {ticker}")

    # yfinance >= 0.2.40 returns MultiIndex columns for download() sometimes.
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = ["_".join([str(x) for x in col if x is not None]).strip() for col in df.columns]

        rename_map: dict[str, str] = {}
        for col in df.columns:
            lower = col.lower()
            if "close" in lower:
                rename_map[col] = "Close"
            elif "open" in lower:
                rename_map[col] = "Open"
            elif "high" in lower:
                rename_map[col] = "High"
            elif "low" in lower:
                rename_map[col] = "Low"
            elif "volume" in lower:
                rename_map[col] = "Volume"
        df = df.rename(columns=rename_map)

    # Ensure required columns exist.
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        # Try case-insensitive match
        col_map = {c.lower(): c for c in df.columns}
        for req in missing:
            if req.lower() in col_map:
                df = df.rename(columns={col_map[req.lower()]: req})

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataFetchError(f"Dados com colunas em falta: {missing}. Colunas recebidas: {list(df.columns)}")

    # Drop rows where Close is NaN
    df = df.dropna(subset=["Close"]).copy()

    # Remove timezone info from index for consistency
    if hasattr(df.index, "tz") and df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    # Enforce numeric types
    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.sort_index()

    # Add log returns
    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
    df = df.dropna(subset=["log_return"]).copy()

    return df


def fetch_from_alpha_vantage(
    ticker: str,
    *,
    api_key: str,
    timeout_s: float = 30.0,
) -> pd.DataFrame:
    """
    Alpha Vantage fallback.

    Nota: para crypto/commodities pode exigir outro endpoint; aqui fica como fallback genérico.
    """
    import requests as _requests  # local import para reduzir overhead

    url = (
        f"https://www.alphavantage.co/query"
        f"?function=TIME_SERIES_DAILY_ADJUSTED"
        f"&symbol={ticker}"
        f"&outputsize=full"
        f"&apikey={api_key}"
    )
    resp = _requests.get(url, timeout=timeout_s)
    data = resp.json()

    ts = data.get("Time Series (Daily)", {})
    if not ts:
        raise DataFetchError(f"Alpha Vantage não devolveu série para {ticker}. Resposta: {str(data)[:200]}")

    df = pd.DataFrame(ts).T
    df.index = pd.to_datetime(df.index)
    df = df.rename(
        columns={
            "1. open": "Open",
            "2. high": "High",
            "3. low": "Low",
            "4. close": "Close",
            "5. adjusted close": "Close",
            "6. volume": "Volume",
        }
    )
    # Em alguns casos '4. close' pode existir mas a chave '5. adjusted close' também; deixamos Close ajustado se existir.
    if "Close" not in df.columns and "4. close" in df.columns:
        df = df.rename(columns={"4. close": "Close"})

    keep_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[keep_cols].astype(float).sort_index()
    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
    return df.dropna(subset=["log_return"]).copy()


def fetch_market_data(
    ticker: str,
    *,
    period: str = "3y",
    interval: Timeframe = "1d",
    cache_dir: Optional[Path] = None,
    cache_ttl_hours: int = 24,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> pd.DataFrame:
    """
    Robust market data fetcher with multiple fallback strategies.

    Priority:
      1. yfinance Ticker.history() with session
      2. yfinance yf.download()
      3. yfinance with Ticker.history() without session
    4. raise DataFetchError with diagnostics
    """
    ticker = ticker.upper().strip()

    # Cache check
    cache_path: Optional[Path] = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        # normalizar símbolos para ficheiros
        safe = ticker.replace("=", "-").replace("^", "IDX-")
        suffix = f"_{interval}" if interval != "1d" else ""
        cache_path = cache_dir / f"{safe}_{period}{suffix}.parquet"
        if cache_path.exists():
            age_hours = (time.time() - cache_path.stat().st_mtime) / 3600.0
            if age_hours < cache_ttl_hours:
                logger.info("Cache hit for %s (%.1fh old)", ticker, age_hours)
                cached = pd.read_parquet(cache_path)
                if "log_return" not in cached.columns and len(cached) > 1:
                    cached["log_return"] = np.log(cached["Close"] / cached["Close"].shift(1))
                    cached = cached.dropna(subset=["log_return"])
                return cached

    # Build session (custom headers)
    config = AppConfig()
    session = _make_session(config)

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        logger.info("Fetching %s — attempt %d/%d", ticker, attempt, max_retries)

        # Strategy A: Ticker.history() with custom session
        try:
            tk = yf.Ticker(ticker, session=session)
            df = tk.history(period=period, interval=interval, auto_adjust=True, actions=False)
            if df is not None and not df.empty:
                df = _clean_dataframe(df, ticker)
                if cache_path is not None:
                    df.to_parquet(cache_path)
                return df
        except Exception as e:
            # No yfinance recente, a sessão esperada pode ser curl_cffi; nesse caso
            # não é uma falha “real”, apenas incompatibilidade de tipo.
            if "requires curl_cffi session" in str(e):
                logger.debug("Strategy A skipped due to session type mismatch: %s", e)
            else:
                logger.warning("Strategy A failed (attempt %d): %s", attempt, e)
            last_error = e

        # Strategy B: yf.download()
        try:
            df = yf.download(
                ticker,
                period=period,
                interval=interval,
                auto_adjust=True,
                actions=False,
                progress=False,
                threads=False,
            )
            if df is not None and not df.empty:
                df = _clean_dataframe(df, ticker)
                if cache_path is not None:
                    df.to_parquet(cache_path)
                return df
        except Exception as e:
            logger.warning("Strategy B failed (attempt %d): %s", attempt, e)
            last_error = e

        # Strategy C: Ticker.history() without session
        try:
            tk = yf.Ticker(ticker)
            df = tk.history(period=period, interval=interval, auto_adjust=True, actions=False)
            if df is not None and not df.empty:
                df = _clean_dataframe(df, ticker)
                if cache_path is not None:
                    df.to_parquet(cache_path)
                return df
        except Exception as e:
            logger.warning("Strategy C failed (attempt %d): %s", attempt, e)
            last_error = e

        if attempt < max_retries:
            logger.info("Waiting %.1fs before retry...", retry_delay * (1.0 + (attempt - 1) * 0.5))
            time.sleep(retry_delay * (1.0 + (attempt - 1) * 0.5))

    # Fallback to Alpha Vantage (optional)
    api_key = os.getenv("ALPHA_VANTAGE_KEY", "demo")
    if api_key:
        try:
            df = fetch_from_alpha_vantage(ticker, api_key=api_key)
            df = df.sort_index()
            df = df.dropna(subset=["log_return"])
            return df
        except Exception as e:
            last_error = e

    # Validate minimum data requirement (daily data -> at least ~60 trading days).
    min_obs = 60 if interval == "1d" else 30
    msg = (
        f"All fetch strategies failed for '{ticker}' after {max_retries} attempts.\n"
        f"Last error: {last_error}\n\n"
        "Troubleshooting tips:\n"
        "  1. Verify ticker is valid: https://finance.yahoo.com/quote/<TICKER>\n"
        "  2. Try different ticker to isolate issue\n"
        "  3. Check internet connection and firewall/proxy\n"
        "  4. Ensure deps: yfinance + curl_cffi + peewee\n"
        f"  5. For minimum history: need >= {min_obs} rows.\n"
    )
    raise DataFetchError(msg)


def fetch_dividend_data(
    ticker: str,
    *,
    period: str = "3y",
) -> pd.DataFrame:
    """
    Fetch dividend payment history for a ticker.

    Returns DataFrame with columns: [Date, Dividend, DividendYield]
    where DividendYield = Dividend / Close_price_on_ex_date
    """
    ticker = ticker.upper().strip()

    tk = yf.Ticker(ticker)
    dividends = tk.dividends
    if dividends is None or dividends.empty:
        return pd.DataFrame()

    # Fetch close prices (not auto-adjusted) to align to ex-dividend dates.
    hist = tk.history(period=period, auto_adjust=False)
    if hist is None or hist.empty or "Close" not in hist.columns:
        return pd.DataFrame()

    # Normalize timezone for reindexing.
    if hasattr(dividends.index, "tz") and dividends.index.tz is not None:
        ex_dates = dividends.index.tz_localize(None)
    else:
        ex_dates = dividends.index
    if hasattr(hist.index, "tz") and hist.index.tz is not None:
        hist = hist.copy()
        hist.index = hist.index.tz_localize(None)

    hist_close = hist["Close"].sort_index()
    ex_close = hist_close.reindex(ex_dates, method="pad")

    div_df = pd.DataFrame(
        {
            "Date": ex_dates,
            "Dividend": dividends.to_numpy(dtype=float),
            "DividendYield": dividends.to_numpy(dtype=float) / ex_close.to_numpy(dtype=float),
        }
    )
    div_df = div_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Dividend", "DividendYield"]).sort_values("Date")
    return div_df.reset_index(drop=True)


def fetch_ohlcv(
    ticker: str,
    *,
    period: str,
    interval: Timeframe = "1d",
    config: AppConfig,
    use_cache: bool = True,
) -> FetchResult:
    """
    Obtém OHLCV com `yfinance` (via `fetch_market_data`) e devolve o schema do projeto:

    - Colunas: `open`, `high`, `low`, `close`, `volume`, `log_returns`
    - Index: Date sem timezone
    """
    ticker = ticker.strip().upper()

    cache_dir = config.CACHE_DIR if use_cache else None
    df_raw = fetch_market_data(
        ticker,
        period=period,
        interval=interval,
        cache_dir=cache_dir,
        cache_ttl_hours=config.CACHE_TTL_HOURS,
        max_retries=int(config.YFINANCE_MAX_RETRIES),
        retry_delay=float(config.YFINANCE_RETRY_BACKOFF_SEC),
    )

    # Converte para o schema interno (lowercase + nomes esperados).
    df = df_raw.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
            "log_return": "log_returns",
        }
    )

    required = ["open", "high", "low", "close", "volume", "log_returns"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataFetchError(f"Falha ao normalizar colunas para {ticker}. Faltam: {missing}")

    # Limpeza de missing values (mantém consistência temporal via forward-fill)
    df = df.sort_index()
    df[["open", "high", "low", "close"]] = df[["open", "high", "low", "close"]].ffill()
    if df["volume"].isna().any():
        df["volume"] = df["volume"].fillna(0)

    df = df.dropna(subset=["close", "log_returns"]).copy()

    # Validar mínimo de dados (para estimar mu/sigma e/ou GARCH).
    min_obs = 60 if interval == "1d" else 30
    if len(df) < min_obs:
        raise InsufficientDataError(f"Poucas observações ({len(df)}) para {ticker} (min={min_obs}).")

    # Detecção de outliers extremos (log apenas; não remove por defeito)
    lr = df["log_returns"].to_numpy(dtype=float)
    if np.isfinite(lr).all():
        mu = float(np.nanmean(lr))
        sd = float(np.nanstd(lr, ddof=1)) if len(lr) > 2 else 0.0
        if sd > 0:
            z = np.abs((lr - mu) / sd)
            n_outliers = int(np.sum(z > 10.0))
            if n_outliers > 0:
                config.logger.warning(
                    "%s: %d retornos com |z|>10 (possível outlier/dado). Mantidos para modelagem de cauda.",
                    ticker,
                    n_outliers,
                )

    return FetchResult(ticker=ticker, df=df, period=period, interval=interval)

