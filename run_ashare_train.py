#!/usr/bin/env python3
"""
A-Share AlphaGPT Training & Backtesting Script

This script runs the complete pipeline:
1. Fetch HS300 historical data (with smart caching)
2. Compute features for StackVM
3. Train AlphaGPT model (symbolic factor mining via RL)
4. Run a detailed backtest using the best discovered formula
"""
import os

# Bypass proxy for Chinese data sources
os.environ['no_proxy'] = '*'
os.environ['NO_PROXY'] = '*'
for var in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'ALL_PROXY', 'all_proxy']:
    os.environ.pop(var, None)

import asyncio
import json
import torch
from torch.distributions import Categorical
from datetime import datetime
from pathlib import Path
from loguru import logger
from tqdm import tqdm

from data_pipeline.config import Config
from data_pipeline.providers.ashare import AShareProvider
from model_core.config import ModelConfig
from model_core.factors import FeatureEngineer
from model_core.alphagpt import AlphaGPT, NewtonSchulzLowRankDecay, StableRankMonitor
from model_core.vm import StackVM
from model_core.backtest_ashare import AShareBacktest


# ══════════════════════════════════════════════════════════════════════════════
# Step 1: Data Fetching (reuse AShareProvider, same as run_ashare_backtest_simple)
# ══════════════════════════════════════════════════════════════════════════════

async def fetch_data(limit: int = None):
    """Fetch historical data for HS300 constituents with caching."""
    logger.info("=" * 60)
    logger.info("Step 1: Fetching HS300 Data")
    logger.info("=" * 60)

    cache_dir = Path("data/cache/ashare")
    cache_dir.mkdir(parents=True, exist_ok=True)

    provider = AShareProvider(cache_dir="data/cache/ashare", rate_limit=1.5, max_concurrency=3)

    stocks = await provider.get_index_constituents(
        index_code=Config.ASHARE_INDEX_CODE,
        limit=limit or 500,   # 500 = fetch all HS300 constituents (300+)
    )

    logger.info(f"Found {len(stocks)} stocks in index {Config.ASHARE_INDEX_CODE}")
    if not stocks:
        return {}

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


# ══════════════════════════════════════════════════════════════════════════════
# Step 2: Data Tensor Preparation
# ══════════════════════════════════════════════════════════════════════════════

def prepare_tensors(all_data: dict):
    """
    Convert raw data to PyTorch tensors and compute features for StackVM.

    Returns:
        dict with keys: feat_tensor, raw_data_cache, target_ret, symbols, dates,
                        backtest_start_idx
    """
    logger.info("=" * 60)
    logger.info("Step 2: Preparing Data Tensors & Features")
    logger.info("=" * 60)

    # Collect all dates
    all_dates = set()
    for symbol, records in all_data.items():
        for r in records:
            all_dates.add(r['timestamp'])

    sorted_dates = sorted(all_dates)
    date_to_idx = {d: i for i, d in enumerate(sorted_dates)}

    n_stocks = len(all_data)
    n_days = len(sorted_dates)
    logger.info(f"Data shape: {n_stocks} stocks × {n_days} days")

    # Auto-detect MPS (Apple Silicon) or CUDA
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    logger.info(f"Using device: {device}")

    # Initialize tensors
    # Initialize tensors on CPU first (to avoid slow element-wise access on GPU/MPS)
    # They will be moved to device later if needed
    dtype = torch.float32
    open_t  = torch.zeros(n_stocks, n_days, dtype=dtype)
    high_t  = torch.zeros(n_stocks, n_days, dtype=dtype)
    low_t   = torch.zeros(n_stocks, n_days, dtype=dtype)
    close_t = torch.zeros(n_stocks, n_days, dtype=dtype)
    volume_t = torch.zeros(n_stocks, n_days, dtype=dtype)
    amount_t = torch.zeros(n_stocks, n_days, dtype=dtype)

    symbols = list(all_data.keys())

    for i, symbol in enumerate(symbols):
        for r in all_data[symbol]:
            t = date_to_idx[r['timestamp']]
            open_t[i, t]  = r['open']
            high_t[i, t]  = r['high']
            low_t[i, t]   = r['low']
            close_t[i, t] = r['close']
            volume_t[i, t] = r['volume']
            amount_t[i, t] = r.get('amount', r['volume'] * r['close'])

    # Forward fill missing values
    for t in range(1, n_days):
        mask = close_t[:, t] == 0
        close_t[mask, t] = close_t[mask, t-1]
        open_t[mask, t]  = open_t[mask, t-1]
        high_t[mask, t]  = high_t[mask, t-1]
        low_t[mask, t]   = low_t[mask, t-1]

    # Raw data dict for FeatureEngineer & backtesting
    raw_data_cache = {
        'open': open_t,
        'high': high_t,
        'low': low_t,
        'close': close_t,
        'volume': volume_t,
        'amount': amount_t,
        # For FeatureEngineer compatibility (Meme indicators)
        'liquidity': amount_t,
        'fdv': amount_t * 10,
    }

    # Compute features for StackVM (6-dim)
    feat_tensor = FeatureEngineer.compute_features(raw_data_cache)
    logger.info(f"Feature tensor shape: {feat_tensor.shape}")

    # Compute target returns: log return of open[t+1] to open[t+2]
    # This represents "buying at next day's open, selling at the day after's open"
    op = raw_data_cache['open']
    t1 = torch.roll(op, -1, dims=1)
    t2 = torch.roll(op, -2, dims=1)
    target_ret = torch.log(t2 / (t1 + 1e-9))
    target_ret[:, -2:] = 0.0

    # Find backtest start index
    backtest_start_ts = datetime.strptime(Config.ASHARE_BACKTEST_START, '%Y%m%d').timestamp()
    backtest_start_idx = 0
    for i, ts in enumerate(sorted_dates):
        if ts >= backtest_start_ts:
            backtest_start_idx = i
            break

    logger.info(f"Total days: {n_days}, Backtest start idx: {backtest_start_idx} "
                f"({n_days - backtest_start_idx} backtest days)")

    return {
        'feat_tensor': feat_tensor,
        'raw_data_cache': raw_data_cache,
        'target_ret': target_ret,
        'symbols': symbols,
        'dates': sorted_dates,
        'backtest_start_idx': backtest_start_idx,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Step 3: AlphaGPT Training (Symbolic Factor Mining via RL)
# ══════════════════════════════════════════════════════════════════════════════

def train_alphagpt(data: dict, train_steps: int = None, batch_size: int = None):
    """
    Train AlphaGPT to discover profitable factor formulas.

    Args:
        data: Output of prepare_tensors()
        train_steps: Number of RL steps (default: ModelConfig.TRAIN_STEPS)
        batch_size: RL batch size (default: ModelConfig.BATCH_SIZE)

    Returns:
        best_formula: List of token IDs for the best formula
        best_score: Best fitness score achieved
        training_history: Dict with training metrics
    """
    logger.info("=" * 60)
    logger.info("Step 3: Training AlphaGPT (Factor Mining)")
    logger.info("=" * 60)

    train_steps = train_steps or ModelConfig.TRAIN_STEPS
    # Use smaller batch for local Mac training (CPU/MPS overhead on small ops)
    batch_size = 32
    
    # Auto-detect MPS (Apple Silicon) or CUDA for Model
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    # VM Execution Device: CPU is often faster for sequential small ops than MPS
    vm_device = torch.device("cpu")

    # ── Slice data to training set only (before backtest_start_idx) ──
    split_idx = data['backtest_start_idx']
    logger.info(f"Using training data only: days [0, {split_idx}) out of {data['feat_tensor'].shape[2]} total")

    # feat_tensor shape: (n_stocks, n_features, n_days) → slice dim=2
    # Move to VM device (CPU) to avoid MPS dispatch overhead in loop
    feat_tensor = data['feat_tensor'][:, :, :split_idx].to(vm_device)
    # target_ret shape: (n_stocks, n_days) → slice dim=1
    target_ret = data['target_ret'][:, :split_idx].to(vm_device)
    # raw_data_cache: each value is (n_stocks, n_days) → slice dim=1
    raw_data_cache = {k: v[:, :split_idx].to(vm_device) for k, v in data['raw_data_cache'].items()}

    # Initialize model
    model = AlphaGPT().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Low-Rank Decay regularizer
    lord_opt = NewtonSchulzLowRankDecay(
        model.named_parameters(),
        decay_rate=1e-3,
        num_iterations=5,
        target_keywords=["q_proj", "k_proj", "attention", "qk_norm"]
    )
    rank_monitor = StableRankMonitor(model, target_keywords=["q_proj", "k_proj"])

    # StackVM for formula execution
    vm = StackVM()

    # A-Share backtester for reward calculation
    bt = AShareBacktest()

    best_score = -float('inf')
    best_formula = None
    training_history = {
        'step': [],
        'avg_reward': [],
        'best_score': [],
        'stable_rank': [],
    }

    logger.info(f"Training config: {train_steps} steps, batch_size={batch_size}, "
                f"device={device}")
    logger.info(f"LoRD regularization enabled")

    pbar = tqdm(range(train_steps), desc="Training")

    for step in pbar:
        bs = batch_size
        inp = torch.zeros((bs, 1), dtype=torch.long, device=device)

        log_probs = []
        tokens_list = []

        # Generate formula tokens autoregressively
        for _ in range(ModelConfig.MAX_FORMULA_LEN):
            logits, _, _ = model(inp)
            # Guard against NaN logits
            if torch.isnan(logits).any():
                logits = torch.nan_to_num(logits, nan=0.0)
            dist = Categorical(logits=logits)
            action = dist.sample()

            log_probs.append(dist.log_prob(action))
            tokens_list.append(action)
            inp = torch.cat([inp, action.unsqueeze(1)], dim=1)

        seqs = torch.stack(tokens_list, dim=1)

        # Evaluate each formula
        rewards = torch.zeros(bs, device=device)

        for i in range(bs):
            formula = seqs[i].tolist()

            # Execute formula on VM device (CPU)
            # This avoids MPS synchronization overhead for small ops
            res = vm.execute(formula, feat_tensor)

            if res is None:
                rewards[i] = -5.0
                continue

            if res.std() < 1e-4:
                rewards[i] = -2.0
                continue

            # Evaluate using A-Share backtester on VM device (CPU)
            score, ret_val = bt.evaluate(res, raw_data_cache, target_ret)
            rewards[i] = score.to(device) # Move back to model device for gradient

            if score.item() > best_score:
                best_score = score.item()
                best_formula = formula
                tqdm.write(
                    f"[★] New Best: Score {score:.2f} | "
                    f"Return {ret_val:.2%} | "
                    f"Formula {formula}"
                )

        # REINFORCE update
        adv = (rewards - rewards.mean()) / (rewards.std() + 1e-5)

        loss = 0
        for t in range(len(log_probs)):
            loss += -log_probs[t] * adv

        loss = loss.mean()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

        # Apply LoRD regularization
        lord_opt.step()

        # Logging
        avg_reward = rewards.mean().item()
        postfix = {
            'AvgRew': f"{avg_reward:.3f}",
            'Best': f"{best_score:.3f}",
        }

        if step % 100 == 0:
            stable_rank = rank_monitor.compute()
            postfix['Rank'] = f"{stable_rank:.2f}"
            training_history['stable_rank'].append(stable_rank)

        training_history['step'].append(step)
        training_history['avg_reward'].append(avg_reward)
        training_history['best_score'].append(best_score)

        pbar.set_postfix(postfix)

    pbar.close()

    # Save results
    save_dir = Path("data/ashare_train_results")
    save_dir.mkdir(parents=True, exist_ok=True)

    with open(save_dir / "best_formula.json", "w") as f:
        json.dump({"formula": best_formula, "score": best_score}, f, indent=2)

    with open(save_dir / "training_history.json", "w") as f:
        json.dump(training_history, f)

    # Save model checkpoint
    torch.save(model.state_dict(), save_dir / "alphagpt_ashare.pt")

    logger.info(f"Training complete!")
    logger.info(f"  Best score: {best_score:.4f}")
    logger.info(f"  Best formula: {best_formula}")
    logger.info(f"  Results saved to {save_dir}/")

    return best_formula, best_score, training_history, model


# ══════════════════════════════════════════════════════════════════════════════
# Step 4: Final Backtest with Best Formula
# ══════════════════════════════════════════════════════════════════════════════

def run_final_backtest(data: dict, best_formula: list):
    """Run a detailed backtest using the best discovered formula."""
    logger.info("=" * 60)
    logger.info("Step 4: Running Final Backtest with Best Formula")
    logger.info("=" * 60)

    vm = StackVM()
    backtester = AShareBacktest()

    feat_tensor = data['feat_tensor']
    start_idx = data['backtest_start_idx']

    # Execute the best formula to get factors
    factors = vm.execute(best_formula, feat_tensor)
    if factors is None:
        logger.error("Best formula failed to execute!")
        return None

    # Generate signals from factors
    signals = torch.sigmoid(factors[:, start_idx:])
    prices = data['raw_data_cache']['close'][:, start_idx:]
    open_prices = data['raw_data_cache']['open'][:, start_idx:]
    amounts = data['raw_data_cache']['amount'][:, start_idx:]
    bt_dates = data['dates'][start_idx:]

    logger.info(f"Backtest period: {len(bt_dates)} days, "
                f"{signals.shape[0]} stocks")

    results = backtester.run_backtest(
        signals, prices, open_prices, amounts,
        symbols=data['symbols'],
        dates=bt_dates,
    )

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Step 5: Result Printing
# ══════════════════════════════════════════════════════════════════════════════

def print_results(results: dict):
    """Print backtest summary."""
    print(f"\n{'='*55}")
    print("  A-SHARE BACKTEST RESULTS (AlphaGPT Trained Model)")
    print(f"{'='*55}")
    print(f"  Initial Capital:    ¥{results['initial_capital']:>14,.2f}")
    print(f"  Final Value:        ¥{results['final_value']:>14,.2f}")
    print(f"  Total Return:        {results['total_return_pct']:>+13.2f}%")
    print(f"  Max Drawdown:        {results['max_drawdown_pct']:>13.2f}%")
    print(f"  Sharpe Ratio:        {results['sharpe_ratio']:>13.2f}")
    print(f"  Trading Days:        {results['n_days']:>13}")
    print(f"  Total Trades:        {results['n_trades']:>13} "
          f"({results['n_buys']} buys, {results['n_sells']} sells)")
    print(f"  Total Costs:        ¥{results['total_cost']:>14,.2f}")
    print(f"  Realized PnL:       ¥{results['total_realized_pnl']:>14,.2f}")
    print(f"{'='*55}\n")


def print_trade_log(results: dict, max_trades: int = 50):
    """Print trade log (capped for readability)."""
    trade_log = results.get('trade_log', [])
    if not trade_log:
        print("No trades executed.")
        return

    header = (f"{'Date':<12}{'Symbol':<8}{'Side':<6}{'Shares':>8}"
              f"{'Price':>10}{'Amount':>14}{'Fee':>10}"
              f"{'PnL':>12}  {'Reason':<12}{'Signal':>7}{'Cash':>14}")
    width = len(header)

    print(f"\n{'─' * width}")
    print(f"{'TRADE LOG':^{width}}")
    print(f"{'─' * width}")
    print(header)
    print(f"{'─' * width}")

    reason_map = {'信号强': 'signal_buy', '信号弱': 'signal_low', '流动性不足': 'illiquid'}
    shown = min(len(trade_log), max_trades)

    for t in trade_log[:shown]:
        if isinstance(t['date'], (int, float)):
            date_str = datetime.fromtimestamp(t['date']).strftime('%Y-%m-%d')
        else:
            date_str = str(t['date'])

        action_str = (f"\033[91mSELL\033[0m" if t['action'] == 'SELL'
                      else f"\033[92m BUY\033[0m")
        pnl_str = (f"{t['pnl']:>+12,.2f}" if t['action'] == 'SELL'
                   else f"{'':>12}")
        reason = reason_map.get(t['reason'], t['reason'])

        print(f"{date_str:<12}{t['symbol']:<8}{action_str:<15}{t['shares']:>8}"
              f"{t['price']:>10.2f}{t['amount']:>14,.2f}{t['cost']:>10.2f}"
              f"{pnl_str}  {reason:<12}{t['signal']:>7.3f}{t['cash_after']:>14,.2f}")

    print(f"{'─' * width}")
    if len(trade_log) > max_trades:
        print(f"  ... ({len(trade_log) - max_trades} more trades not shown)")
    print(f"Total: {len(trade_log)} trades\n")


# ══════════════════════════════════════════════════════════════════════════════
# Main Entry Point
# ══════════════════════════════════════════════════════════════════════════════

async def main():
    """Main entry point."""
    logger.info("=" * 60)
    logger.info("AlphaGPT A-Share Training & Backtesting Pipeline")
    logger.info("=" * 60)
    logger.info(f"  Index:           {Config.ASHARE_INDEX_CODE}")
    logger.info(f"  Data Range:      {Config.ASHARE_START_DATE} → {Config.ASHARE_END_DATE}")
    logger.info(f"  Backtest Start:  {Config.ASHARE_BACKTEST_START}")
    logger.info(f"  Initial Capital: ¥{Config.ASHARE_INITIAL_CAPITAL:,.2f}")
    logger.info(f"  Commission:      {Config.ASHARE_COMMISSION_RATE * 10000:.3f}‱ (免五)")
    logger.info(f"  Train Steps:     {ModelConfig.TRAIN_STEPS}")
    logger.info(f"  Batch Size:      {ModelConfig.BATCH_SIZE}")
    logger.info(f"  Train Steps:     {ModelConfig.TRAIN_STEPS}")
    logger.info(f"  Batch Size:      32 (Optimized for M3/16GB)")

    # Auto-detect device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    logger.info(f"  Model Device:    {device}")
    logger.info(f"  VM Device:       cpu (Avoids MPS dispatch overhead)")

    # Step 1: Fetch data
    all_data = await fetch_data()
    if not all_data:
        logger.error("No data fetched. Exiting.")
        return

    # Step 2: Prepare tensors & features
    data = prepare_tensors(all_data)

    # Step 3: Train AlphaGPT
    best_formula, best_score, history, model = train_alphagpt(data)

    if best_formula is None:
        logger.error("Training failed to find any valid formula. Exiting.")
        return

    # Step 4: Final backtest
    results = run_final_backtest(data, best_formula)
    if results is None:
        logger.error("Final backtest failed. Exiting.")
        return

    # Step 5: Print results
    print_trade_log(results)
    print_results(results)

    logger.success("Pipeline completed!")


if __name__ == "__main__":
    asyncio.run(main())
