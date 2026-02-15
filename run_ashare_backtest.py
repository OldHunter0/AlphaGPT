#!/usr/bin/env python3
"""
A-Share Backtesting Script

This script runs the complete pipeline for A-share stock backtesting:
1. Fetch historical data using akshare
2. Generate factors
3. Run backtest
4. Report results
"""
import os

# Clear proxy environment variables before importing akshare
# This ensures direct connection to Chinese financial data sources
# Configure environment to use direct connection (bypass system proxy)
# This is required when using TUN mode or when system proxy is causing issues
os.environ['no_proxy'] = '*'
os.environ['NO_PROXY'] = '*'
for var in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'ALL_PROXY', 'all_proxy']:
    os.environ.pop(var, None)

import asyncio
import torch
import pandas as pd
from datetime import datetime
from pathlib import Path
from loguru import logger
from tqdm import tqdm

from data_pipeline.config import Config
from data_pipeline.providers.ashare import AShareProvider
from model_core.factors import FeatureEngineer, AdvancedFactorEngineer
from model_core.backtest_ashare import AShareBacktest


async def fetch_data():
    """Fetch historical data for A-share stocks using batch API"""
    logger.info("=" * 50)
    logger.info("Step 1: Fetching A-Share Data")
    logger.info("=" * 50)
    
    # Ensure cache directory exists
    cache_dir = Path("data/cache/ashare")
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    provider = AShareProvider(cache_dir="data/cache/ashare", rate_limit=1.5, max_concurrency=3)
    
    # Get index constituents
    stocks = await provider.get_index_constituents(
        index_code=Config.ASHARE_INDEX_CODE,
        limit=50  # Start with 50 stocks for faster testing
    )
    
    logger.info(f"Found {len(stocks)} stocks in index {Config.ASHARE_INDEX_CODE}")
    
    if not stocks:
        return {}
    
    # Batch fetch with concurrency control and smart caching
    symbols = [s['address'] for s in stocks]
    
    pbar = tqdm(total=len(symbols), desc="Fetching stock data")
    
    def on_progress(done, total):
        pbar.n = done
        pbar.refresh()
    
    all_data = await provider.batch_fetch_histories(
        symbols=symbols,
        start_date=Config.ASHARE_START_DATE,
        end_date=Config.ASHARE_END_DATE,
        adjust='qfq',
        progress_callback=on_progress,
    )
    
    pbar.close()
    
    # Filter out empty results
    all_data = {sym: records for sym, records in all_data.items() if records}
    
    logger.info(f"Successfully fetched data for {len(all_data)} stocks")
    return all_data


def prepare_tensors(all_data: dict, backtest_start: str = None):
    """
    Convert raw data to PyTorch tensors for backtesting
    
    Args:
        all_data: Dict mapping symbol -> list of OHLCV records
        backtest_start: Start date for backtest (format: YYYYMMDD)
        
    Returns:
        Dict with tensor data
    """
    logger.info("=" * 50)
    logger.info("Step 2: Preparing Data Tensors")
    logger.info("=" * 50)
    
    backtest_start = backtest_start or Config.ASHARE_BACKTEST_START
    backtest_start_ts = datetime.strptime(backtest_start, '%Y%m%d').timestamp()
    
    # Find common date range
    all_dates = set()
    for symbol, records in all_data.items():
        for r in records:
            all_dates.add(r['timestamp'])
    
    sorted_dates = sorted(all_dates)
    date_to_idx = {d: i for i, d in enumerate(sorted_dates)}
    
    n_stocks = len(all_data)
    n_days = len(sorted_dates)
    
    logger.info(f"Data shape: {n_stocks} stocks x {n_days} days")
    
    # Initialize tensors
    open_t = torch.zeros(n_stocks, n_days)
    high_t = torch.zeros(n_stocks, n_days)
    low_t = torch.zeros(n_stocks, n_days)
    close_t = torch.zeros(n_stocks, n_days)
    volume_t = torch.zeros(n_stocks, n_days)
    amount_t = torch.zeros(n_stocks, n_days)
    
    symbols = list(all_data.keys())
    
    for i, symbol in enumerate(symbols):
        records = all_data[symbol]
        for r in records:
            t = date_to_idx[r['timestamp']]
            open_t[i, t] = r['open']
            high_t[i, t] = r['high']
            low_t[i, t] = r['low']
            close_t[i, t] = r['close']
            volume_t[i, t] = r['volume']
            amount_t[i, t] = r.get('amount', r['volume'] * r['close'])
    
    # Forward fill missing values
    for t in range(1, n_days):
        mask = close_t[:, t] == 0
        close_t[mask, t] = close_t[mask, t-1]
        open_t[mask, t] = open_t[mask, t-1]
        high_t[mask, t] = high_t[mask, t-1]
        low_t[mask, t] = low_t[mask, t-1]
    
    # Find backtest start index
    backtest_start_idx = 0
    for i, ts in enumerate(sorted_dates):
        if ts >= backtest_start_ts:
            backtest_start_idx = i
            break
    
    logger.info(f"Backtest starts at index {backtest_start_idx} ({len(sorted_dates) - backtest_start_idx} days)")
    
    # Calculate forward returns
    close_shifted = torch.roll(close_t, -1, dims=1)
    close_shifted[:, -1] = close_t[:, -1]
    target_ret = (close_shifted - close_t) / (close_t + 1e-9)
    
    return {
        'open': open_t,
        'high': high_t,
        'low': low_t,
        'close': close_t,
        'volume': volume_t,
        'amount': amount_t,
        'target_ret': target_ret,
        'symbols': symbols,
        'dates': sorted_dates,
        'backtest_start_idx': backtest_start_idx,
        # For compatibility with crypto factors (use amount as liquidity proxy)
        'liquidity': amount_t,
        'fdv': amount_t * 10,  # Approximate market cap proxy
    }


def generate_factors(data: dict):
    """Generate trading factors from price data"""
    logger.info("=" * 50)
    logger.info("Step 3: Generating Factors")
    logger.info("=" * 50)
    
    # Use the advanced factor engineer
    engineer = AdvancedFactorEngineer()
    
    raw_dict = {
        'open': data['open'],
        'high': data['high'],
        'low': data['low'],
        'close': data['close'],
        'volume': data['volume'],
        'liquidity': data['liquidity'],
        'fdv': data['fdv'],
    }
    
    features = engineer.compute_advanced_features(raw_dict)
    logger.info(f"Generated features shape: {features.shape}")
    
    # Simple factor combination: mean of normalized features
    # In production, this would be learned by the model
    combined_factor = features.mean(dim=1)
    
    return combined_factor


def run_backtest(data: dict, factors: torch.Tensor):
    """Run backtest using generated factors"""
    logger.info("=" * 50)
    logger.info("Step 4: Running Backtest")
    logger.info("=" * 50)
    
    backtester = AShareBacktest()
    
    # Slice to backtest period only
    start_idx = data['backtest_start_idx']
    
    signals = torch.sigmoid(factors[:, start_idx:])
    prices = data['close'][:, start_idx:]
    amounts = data['amount'][:, start_idx:]
    bt_dates = data['dates'][start_idx:]
    
    logger.info(f"Backtest period: {prices.shape[1]} days")
    
    results = backtester.run_backtest(
        signals, prices, amounts,
        symbols=data['symbols'],
        dates=bt_dates,
    )
    
    return results


def print_results(results: dict):
    """Print backtest results"""
    logger.info("=" * 50)
    logger.info("Backtest Results")
    logger.info("=" * 50)
    
    print(f"\n{'='*50}")
    print("A-SHARE BACKTEST RESULTS")
    print(f"{'='*50}")
    print(f"Initial Capital:    ¥{results['initial_capital']:,.2f}")
    print(f"Final Value:        ¥{results['final_value']:,.2f}")
    print(f"Total Return:       {results['total_return_pct']:+.2f}%")
    print(f"Max Drawdown:       {results['max_drawdown_pct']:.2f}%")
    print(f"Sharpe Ratio:       {results['sharpe_ratio']:.2f}")
    print(f"Trading Days:       {results['n_days']}")
    print(f"Total Trades:       {results['n_trades']} ({results['n_buys']} buys, {results['n_sells']} sells)")
    print(f"Total Costs:        ¥{results['total_cost']:,.2f}")
    print(f"Realized PnL:       ¥{results['total_realized_pnl']:,.2f}")
    print(f"{'='*50}\n")


def print_trade_log(results: dict):
    """Print trade log table"""
    trade_log = results.get('trade_log', [])
    if not trade_log:
        print("No trades executed.")
        return
    
    # Use all-ASCII to avoid CJK double-width alignment issues
    # Side column is 6 chars wide in header; ANSI color adds 9 invisible chars
    # so data rows use <15 (6 visible + 9 ANSI) to align with header's <6
    header = (f"{'Date':<12}{'Symbol':<8}{'Side':<6}{'Shares':>8}"
              f"{'Price':>10}{'Amount':>14}{'Fee':>10}"
              f"{'PnL':>12}  {'Reason':<12}{'Signal':>7}{'Cash':>14}")
    width = len(header)
    
    print(f"\n{'─' * width}")
    print(f"{'TRADE LOG':^{width}}")
    print(f"{'─' * width}")
    print(header)
    print(f"{'─' * width}")
    
    # Map Chinese reasons to English
    reason_map = {'信号强': 'signal_buy', '信号弱': 'signal_low', '流动性不足': 'illiquid'}
    
    for t in trade_log:
        # Format date
        if isinstance(t['date'], (int, float)):
            date_str = datetime.fromtimestamp(t['date']).strftime('%Y-%m-%d')
        else:
            date_str = str(t['date'])
        
        # 4 visible chars + 9 ANSI chars = pad to 15 to match header width of 6
        action_str = f"\033[91mSELL\033[0m" if t['action'] == 'SELL' else f"\033[92m BUY\033[0m"
        pnl_str = f"{t['pnl']:>+12,.2f}" if t['action'] == 'SELL' else f"{'':>12}"
        reason = reason_map.get(t['reason'], t['reason'])
        
        print(f"{date_str:<12}{t['symbol']:<8}{action_str:<15}{t['shares']:>8}"
              f"{t['price']:>10.2f}{t['amount']:>14,.2f}{t['cost']:>10.2f}"
              f"{pnl_str}  {reason:<12}{t['signal']:>7.3f}{t['cash_after']:>14,.2f}")
    
    print(f"{'─' * width}")
    print(f"Total: {len(trade_log)} trades\n")


async def main():
    """Main entry point"""
    logger.info("Starting A-Share Backtesting Pipeline")
    logger.info(f"Configuration:")
    logger.info(f"  - Index: {Config.ASHARE_INDEX_CODE}")
    logger.info(f"  - Data Range: {Config.ASHARE_START_DATE} to {Config.ASHARE_END_DATE}")
    logger.info(f"  - Backtest Start: {Config.ASHARE_BACKTEST_START}")
    logger.info(f"  - Initial Capital: ¥{Config.ASHARE_INITIAL_CAPITAL:,.2f}")
    logger.info(f"  - Commission: {Config.ASHARE_COMMISSION_RATE * 10000:.3f}‱ (免五)")
    
    # Step 1: Fetch data
    all_data = await fetch_data()
    
    if not all_data:
        logger.error("No data fetched. Exiting.")
        return
    
    # Step 2: Prepare tensors
    data = prepare_tensors(all_data)
    
    # Step 3: Generate factors
    factors = generate_factors(data)
    
    # Step 4: Run backtest
    results = run_backtest(data, factors)
    
    # Step 5: Print trade log and results
    print_trade_log(results)
    print_results(results)
    
    logger.success("Backtesting pipeline completed!")


if __name__ == "__main__":
    asyncio.run(main())
