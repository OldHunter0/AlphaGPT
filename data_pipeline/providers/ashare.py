"""
A-Share Data Provider using akshare
Provides data fetching for Chinese A-share market stocks

Features:
- Smart caching with date-range awareness and incremental updates
- Batch fetching with asyncio.Semaphore concurrency control
- curl_cffi fallback with TLS fingerprint impersonation
- Exponential backoff retry on transient errors
"""
import os
import akshare as ak
import pandas as pd
import asyncio
import time
import random
from curl_cffi import requests as cffi_requests
from pathlib import Path
from datetime import datetime, timedelta
from loguru import logger
from .base import DataProvider


# ---------------------------------------------------------------------------
# Retry helper
# ---------------------------------------------------------------------------

MAX_RETRIES = 3
BACKOFF_BASE = 2  # seconds


def _is_retryable(exc: Exception) -> bool:
    """Check if an exception is worth retrying."""
    retryable_keywords = ["timeout", "timed out", "connection", "reset",
                          "refused", "temporarily", "503", "429", "too many"]
    msg = str(exc).lower()
    return any(k in msg for k in retryable_keywords)


# ---------------------------------------------------------------------------
# AShareProvider
# ---------------------------------------------------------------------------

class AShareProvider(DataProvider):
    """Data provider for Chinese A-share market using akshare + curl_cffi"""

    def __init__(self, bypass_proxy: bool = True, cache_dir: str = "data/cache/ashare",
                 rate_limit: float = 1.5, max_concurrency: int = 3):
        self.cache = {}
        self.bypass_proxy = bypass_proxy
        self._saved_proxies = {}
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rate_limit = rate_limit
        self.max_concurrency = max_concurrency

        # Stats for logging
        self._stats_cache_hit = 0
        self._stats_cache_partial = 0
        self._stats_fetched = 0
        self._stats_failed = 0

    # ── proxy helpers ──────────────────────────────────────────────────────

    def _disable_proxy(self):
        if not self.bypass_proxy:
            return
        proxy_vars = ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy',
                      'ALL_PROXY', 'all_proxy']
        for var in proxy_vars:
            if var in os.environ:
                self._saved_proxies[var] = os.environ.pop(var)
        for var in ['NO_PROXY', 'no_proxy']:
            if var in os.environ:
                self._saved_proxies[var] = os.environ[var]
            else:
                self._saved_proxies[var] = None
        os.environ['NO_PROXY'] = '*'
        os.environ['no_proxy'] = '*'

    def _restore_proxy(self):
        for var, val in self._saved_proxies.items():
            if val is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = val
        self._saved_proxies = {}

    # ── cache helpers ──────────────────────────────────────────────────────

    def _get_cache_path(self, symbol: str) -> Path:
        return self.cache_dir / f"{symbol}.parquet"

    def _load_cache(self, symbol: str) -> pd.DataFrame | None:
        """Load cached parquet for a symbol, return None if not found."""
        path = self._get_cache_path(symbol)
        if path.exists():
            try:
                df = pd.read_parquet(path)
                if not df.empty:
                    logger.debug(f"Loaded {symbol} from cache ({len(df)} rows)")
                    return df
            except Exception as e:
                logger.warning(f"Failed to load cache for {symbol}: {e}")
        return None

    def _save_cache(self, symbol: str, df: pd.DataFrame):
        if df is None or df.empty:
            return
        try:
            path = self._get_cache_path(symbol)
            df.to_parquet(path, index=False)
        except Exception as e:
            logger.warning(f"Failed to save cache for {symbol}: {e}")

    def _cache_covers_range(self, cached_df: pd.DataFrame,
                            start_date: str, end_date: str) -> str:
        """
        Check whether the cached data covers the requested date range.

        Returns:
            'full'    – cache fully covers [start_date, end_date]
            'partial' – cache has some data but is missing newer dates
            'none'    – cache is empty / unusable
        """
        try:
            date_col = '日期'
            if date_col not in cached_df.columns:
                return 'none'

            dates = pd.to_datetime(cached_df[date_col])
            cache_min = dates.min().strftime('%Y%m%d')
            cache_max = dates.max().strftime('%Y%m%d')

            # Allow 5-day tolerance on start side too (start_date may be a
            # holiday/weekend, first actual trading date is a few days later)
            start_dt = datetime.strptime(start_date, '%Y%m%d')
            cache_min_dt = datetime.strptime(cache_min, '%Y%m%d')
            if (cache_min_dt - start_dt).days > 5:
                return 'none'

            cache_max_dt = datetime.strptime(cache_max, '%Y%m%d')
            end_dt = datetime.strptime(end_date, '%Y%m%d')

            if cache_max_dt >= end_dt:
                return 'full'

            # Allow 5-day tolerance on end side (weekends, holidays, or
            # end_date slightly beyond last available trading day)
            if (end_dt - cache_max_dt).days <= 5:
                return 'full'

            return 'partial'
        except Exception:
            return 'none'

    def _get_cache_max_date(self, cached_df: pd.DataFrame) -> str | None:
        """Return the latest date string (YYYYMMDD) in the cached DataFrame."""
        try:
            dates = pd.to_datetime(cached_df['日期'])
            return dates.max().strftime('%Y%m%d')
        except Exception:
            return None

    def _merge_cache(self, old_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
        """Merge old cached data with newly fetched incremental data."""
        combined = pd.concat([old_df, new_df], ignore_index=True)
        # Deduplicate by date, keep the latest version
        combined = combined.drop_duplicates(subset=['日期'], keep='last')
        combined = combined.sort_values('日期').reset_index(drop=True)
        return combined

    # ── network: curl_cffi fetch ───────────────────────────────────────────

    def _fetch_via_curl_cffi(self, symbol: str, start_date: str,
                             end_date: str, adjust: str = 'qfq') -> pd.DataFrame:
        """
        Fetch daily OHLCV from Eastmoney using curl_cffi.
        Uses TLS fingerprint impersonation (Chrome) to bypass server-side
        fingerprint checks that block standard Python requests.
        """
        market_code = 1 if symbol.startswith("6") else 0
        adjust_dict = {"qfq": "1", "hfq": "2", "": "0"}

        base_url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
        params = {
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
            "ut": "7eea3edcaed734bea9cbfc24409ed989",
            "klt": "101",
            "fqt": adjust_dict.get(adjust, "1"),
            "secid": f"{market_code}.{symbol}",
            "beg": start_date,
            "end": end_date,
        }

        headers = {
            "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                           "AppleWebKit/537.36 (KHTML, like Gecko) "
                           "Chrome/120.0.0.0 Safari/537.36"),
            "Referer": "https://quote.eastmoney.com/",
        }

        resp = cffi_requests.get(
            base_url, params=params, headers=headers,
            impersonate="chrome110", timeout=15,
        )

        if resp.status_code != 200:
            raise ConnectionError(f"HTTP {resp.status_code} for {symbol}")

        data_json = resp.json()
        if not (data_json.get("data") and data_json["data"].get("klines")):
            logger.debug(f"No klines in response for {symbol}")
            return pd.DataFrame()

        # Parse klines – each line: "日期,开盘,收盘,最高,最低,成交量,成交额,振幅,涨跌幅,涨跌额,换手率"
        rows = [item.split(",") for item in data_json["data"]["klines"]]
        columns = ["日期", "开盘", "收盘", "最高", "最低", "成交量", "成交额",
                    "振幅", "涨跌幅", "涨跌额", "换手率"]
        # Handle variable column count gracefully
        n_cols = min(len(columns), len(rows[0]) if rows else 0)
        df = pd.DataFrame([r[:n_cols] for r in rows], columns=columns[:n_cols])

        # Cast numeric columns
        for col in ["开盘", "收盘", "最高", "最低", "成交量", "成交额"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        return df

    # ── single stock fetch with retry ──────────────────────────────────────

    async def _fetch_single_with_retry(self, symbol: str, start_date: str,
                                       end_date: str, adjust: str = 'qfq') -> pd.DataFrame:
        """
        Fetch data for a single stock with exponential backoff retry.
        Tries akshare first, falls back to curl_cffi.
        """
        last_exc = None

        for attempt in range(MAX_RETRIES):
            try:
                # Try akshare first
                self._disable_proxy()
                df = ak.stock_zh_a_hist(
                    symbol=symbol, period="daily",
                    start_date=start_date, end_date=end_date, adjust=adjust,
                )
                self._restore_proxy()
                if df is not None and not df.empty:
                    return df
            except Exception as e:
                self._restore_proxy()
                last_exc = e
                logger.debug(f"akshare attempt {attempt+1} failed for {symbol}: {e}")

            # Fallback: curl_cffi
            try:
                df = self._fetch_via_curl_cffi(symbol, start_date, end_date, adjust)
                if df is not None and not df.empty:
                    return df
            except Exception as e:
                last_exc = e
                logger.debug(f"curl_cffi attempt {attempt+1} failed for {symbol}: {e}")

            # Decide whether to retry
            if last_exc and not _is_retryable(last_exc):
                logger.warning(f"Non-retryable error for {symbol}: {last_exc}")
                break

            if attempt < MAX_RETRIES - 1:
                wait = BACKOFF_BASE ** (attempt + 1) + random.random()
                logger.info(f"Retrying {symbol} in {wait:.1f}s (attempt {attempt+2}/{MAX_RETRIES})")
                await asyncio.sleep(wait)

        logger.error(f"All attempts failed for {symbol}: {last_exc}")
        return pd.DataFrame()

    # ── smart fetch (single stock, cache-aware) ────────────────────────────

    async def get_stock_history(self, symbol: str, start_date: str = None,
                                end_date: str = None, days: int = None,
                                adjust: str = 'qfq'):
        """
        Fetch historical daily OHLCV for a stock with smart caching.

        Cache logic:
        - Full hit   → return cached data, zero network requests.
        - Partial hit → only fetch the missing date range, then merge.
        - Miss        → full fetch, then save cache.

        Returns:
            List of OHLCV record dicts.
        """
        # Resolve dates
        if end_date is None:
            end_date = datetime.now().strftime('%Y%m%d')
        if start_date is None:
            if days:
                start_date = (datetime.now() - timedelta(days=days)).strftime('%Y%m%d')
            else:
                start_date = '20240101'

        # ── Step 1: Check cache ──
        cached_df = self._load_cache(symbol)
        df = None

        if cached_df is not None:
            coverage = self._cache_covers_range(cached_df, start_date, end_date)

            if coverage == 'full':
                # Perfect cache hit – no network needed
                df = cached_df
                self._stats_cache_hit += 1
            elif coverage == 'partial':
                # Incremental fetch from cache_max + 1 day
                cache_max = self._get_cache_max_date(cached_df)
                if cache_max:
                    incr_start = (datetime.strptime(cache_max, '%Y%m%d')
                                  + timedelta(days=1)).strftime('%Y%m%d')
                    if incr_start <= end_date:
                        logger.info(f"Incremental fetch for {symbol}: {incr_start} → {end_date}")
                        # Rate limit before network call
                        await asyncio.sleep(self.rate_limit * (0.5 + random.random()))
                        new_df = await self._fetch_single_with_retry(
                            symbol, incr_start, end_date, adjust)
                        if not new_df.empty:
                            df = self._merge_cache(cached_df, new_df)
                            self._save_cache(symbol, df)
                        else:
                            df = cached_df  # Use stale cache if incremental fails
                    else:
                        df = cached_df
                    self._stats_cache_partial += 1
                else:
                    df = cached_df
            # coverage == 'none' falls through to full fetch below

        if df is None:
            # ── Step 2: Full fetch ──
            await asyncio.sleep(self.rate_limit * (0.5 + random.random()))
            df = await self._fetch_single_with_retry(symbol, start_date, end_date, adjust)
            if not df.empty:
                self._save_cache(symbol, df)
                self._stats_fetched += 1
            else:
                self._stats_failed += 1

        if df is None or df.empty:
            return []

        # ── Step 3: Convert to record dicts ──
        return self._df_to_records(symbol, df)

    def _df_to_records(self, symbol: str, df: pd.DataFrame) -> list[dict]:
        """Convert an OHLCV DataFrame to the standard record list format."""
        records = []
        for _, row in df.iterrows():
            trade_date = row['日期']
            if isinstance(trade_date, str):
                ts = int(datetime.strptime(trade_date, '%Y-%m-%d').timestamp())
            elif hasattr(trade_date, 'timestamp'):
                ts = int(trade_date.timestamp())
            else:
                ts = int(datetime.combine(trade_date, datetime.min.time()).timestamp())

            amount = float(row.get('成交额', 0) or 0)

            records.append({
                'token_address': symbol,
                'chain': 'A-Share',
                'timestamp': ts,
                'open': float(row['开盘']),
                'high': float(row['最高']),
                'low': float(row['最低']),
                'close': float(row['收盘']),
                'volume': float(row['成交量']),
                'amount': amount,
            })
        return records

    # ── batch fetch ────────────────────────────────────────────────────────

    async def batch_fetch_histories(self, symbols: list[str],
                                    start_date: str, end_date: str,
                                    adjust: str = 'qfq',
                                    progress_callback=None) -> dict[str, list]:
        """
        Batch-fetch historical data for multiple stocks with concurrency control.

        Uses asyncio.Semaphore to limit concurrent network requests, preventing
        excessive pressure on the data source server.··

        Args:
            symbols: List of stock codes.
            start_date: Start date (YYYYMMDD).
            end_date: End date (YYYYMMDD).
            adjust: Price adjustment mode.
            progress_callback: Optional callable(done, total) for progress.

        Returns:
            Dict mapping symbol → list of OHLCV records.
        """
        # Reset stats
        self._stats_cache_hit = 0
        self._stats_cache_partial = 0
        self._stats_fetched = 0
        self._stats_failed = 0

        sem = asyncio.Semaphore(self.max_concurrency)
        results: dict[str, list] = {}
        done_count = 0

        async def _fetch_one(sym: str):
            nonlocal done_count
            async with sem:
                records = await self.get_stock_history(
                    sym, start_date=start_date, end_date=end_date, adjust=adjust)
                results[sym] = records
                done_count += 1
                if progress_callback:
                    progress_callback(done_count, len(symbols))

        # Create tasks but run them in batches implicitly via the semaphore
        tasks = [asyncio.create_task(_fetch_one(s)) for s in symbols]
        await asyncio.gather(*tasks, return_exceptions=True)

        # Log summary
        logger.info(
            f"Batch fetch complete: "
            f"{self._stats_cache_hit} cache hits, "
            f"{self._stats_cache_partial} partial (incremental), "
            f"{self._stats_fetched} full fetches, "
            f"{self._stats_failed} failed | "
            f"Total: {len(results)}/{len(symbols)} symbols"
        )

        return results

    # ── index constituents ─────────────────────────────────────────────────

    async def get_trending_tokens(self, limit: int = 100):
        return await self.get_index_constituents('000300', limit=limit)

    async def get_index_constituents(self, index_code: str = '000300',
                                     limit: int = 100):
        """Fetch index constituents (e.g., CSI 300)."""
        try:
            self._disable_proxy()
            df = ak.index_stock_cons_csindex(symbol=index_code)
            self._restore_proxy()

            stocks = []
            for _, row in df.head(limit).iterrows():
                stock_code = row.get('成分券代码', row.get('证券代码', ''))
                stock_name = row.get('成分券名称', row.get('证券简称', ''))
                stocks.append({
                    'address': stock_code,
                    'symbol': stock_code,
                    'name': stock_name,
                    'decimals': 2,
                    'liquidity': 0,
                    'fdv': 0,
                })

            logger.info(f"Fetched {len(stocks)} stocks from index {index_code}")
            return stocks
        except Exception as e:
            self._restore_proxy()
            logger.error(f"Error fetching index constituents: {e}")
            return []

    # ── interface compat ───────────────────────────────────────────────────

    async def get_token_history(self, session, address: str, days: int = 365):
        return await self.get_stock_history(address, days=days)

    def get_all_stocks(self, market: str = 'all'):
        try:
            df = ak.stock_info_a_code_name()
            if market == 'sh':
                df = df[df['code'].str.startswith('6')]
            elif market == 'sz':
                df = df[~df['code'].str.startswith('6')]
            return df
        except Exception as e:
            logger.error(f"Error fetching stock list: {e}")
            return pd.DataFrame()
