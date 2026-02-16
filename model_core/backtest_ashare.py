"""
A-Share Backtesting Module
Implements backtesting logic specific to Chinese A-share market rules
"""
import torch
from data_pipeline.config import Config


class AShareBacktest:
    """
    Backtester for Chinese A-share market
    
    Fee structure:
    - Commission: 0.00854% (万0.854), no minimum (免五)
    - Stamp tax: 0.05% on sell only
    
    Rules:
    - Long only (no short selling for regular accounts)
    - Lot size: 100 shares
    - T+1 settlement (simplified in this implementation)
    """
    
    def __init__(self, initial_capital: float = None):
        self.initial_capital = initial_capital or Config.ASHARE_INITIAL_CAPITAL
        self.commission_rate = Config.ASHARE_COMMISSION_RATE  # 万0.854
        self.stamp_tax_rate = Config.ASHARE_STAMP_TAX_RATE  # 0.05%
        self.lot_size = 100  # Shares per lot
        
    def calculate_buy_cost(self, amount: torch.Tensor) -> torch.Tensor:
        """
        Calculate cost for buying
        
        Args:
            amount: Trading amount (price * shares)
            
        Returns:
            Total cost including commission
        """
        commission = amount * self.commission_rate
        return commission
    
    def calculate_sell_cost(self, amount: torch.Tensor) -> torch.Tensor:
        """
        Calculate cost for selling
        
        Args:
            amount: Trading amount (price * shares)
            
        Returns:
            Total cost including commission and stamp tax
        """
        commission = amount * self.commission_rate
        stamp_tax = amount * self.stamp_tax_rate
        return commission + stamp_tax
    
    def evaluate(self, factors: torch.Tensor, raw_data: dict, target_ret: torch.Tensor):
        """
        Evaluate strategy performance using factors (Rate-based calculation)
        
        Args:
            factors: Factor values (N_stocks x T_time)
            raw_data: Dict containing 'close', 'volume', 'amount' tensors
            target_ret: Forward returns (N_stocks x T_time)
            
        Returns:
            Tuple of (fitness_score, average_cumulative_return)
        """
        amount = raw_data.get('amount', raw_data.get('volume', torch.ones_like(target_ret)))
        
        # Generate trading signal from factors
        signal = torch.sigmoid(factors)
        
        # Filter by liquidity (use trading amount as proxy)
        # Require minimum daily trading amount of 10M RMB
        min_amount = 10_000_000.0
        is_liquid = (amount > min_amount).float()
        
        # Generate position: 1 if signal > threshold and liquid
        # Simulating "Full Position" logic similar to MemeBacktest
        threshold = 0.85
        position = (signal > threshold).float() * is_liquid
        
        # Calculate turnover and trading costs (Rate-based)
        prev_pos = torch.roll(position, 1, dims=1)
        prev_pos[:, 0] = 0
        
        # Position changes
        buy_signal = torch.relu(position - prev_pos)   # 0 -> 1 (Buy)
        sell_signal = torch.relu(prev_pos - position)  # 1 -> 0 (Sell)
        
        # Calculate costs as percentage rates
        # Buy cost: Commission only
        # Sell cost: Commission + Stamp Tax
        buy_cost_rate = self.commission_rate
        sell_cost_rate = self.commission_rate + self.stamp_tax_rate
        
        total_cost = (buy_signal * buy_cost_rate) + (sell_signal * sell_cost_rate)
        
        # Calculate returns (Net of costs)
        # gross_pnl is effectively the asset return when position is 1
        gross_pnl = position * target_ret
        net_pnl = gross_pnl - total_cost
        
        # Performance metrics
        cum_ret = net_pnl.sum(dim=1)
        
        # Penalize large drawdowns
        # Using a simpler drawdown penalty for training stability
        big_drawdowns = (net_pnl < -0.03).float().sum(dim=1)
        
        # Calculate score
        score = cum_ret - (big_drawdowns * 2)
        
        # Penalize inactive strategies
        activity = position.sum(dim=1)
        score = torch.where(activity < 5, torch.tensor(-5.0, device=score.device), score)
        
        final_fitness = torch.median(score)
        return final_fitness, cum_ret.mean().item()
    
    def run_backtest(self, signals: torch.Tensor, prices: torch.Tensor, 
                     open_prices: torch.Tensor = None,
                     amounts: torch.Tensor = None,
                     symbols: list = None, dates: list = None) -> dict:
        """
        Run a full backtest simulation
        
        Logic:
        - Factor > 0.85: Buy at next day's OPEN price
        - Factor < 0.85: Sell at next day's OPEN price
        - Positions are held until sell signal
        
        Args:
            signals: Trading signals (N_stocks x T_time), values 0-1
            prices: Close prices (N_stocks x T_time) for portfolio valuation
            open_prices: Open prices (N_stocks x T_time) for trade execution
            amounts: Trading amounts (N_stocks x T_time, optional)
            symbols: List of stock symbols (for trade log)
            dates: List of date timestamps (for trade log)
            
        Returns:
            Dict with backtest results including trade_log
        """
        n_stocks, n_days = prices.shape
        
        # Use close prices as open prices if not provided (Fallback with warning)
        if open_prices is None:
            print("Warning: open_prices not provided, using prices (close) for execution. This may be inaccurate.")
            open_prices = prices
        
        # Initialize portfolio state
        cash = self.initial_capital
        positions = torch.zeros(n_stocks)  # Shares held
        entry_prices = torch.zeros(n_stocks)  # Entry price for PnL tracking
        portfolio_values = []
        trade_log = []
        
        # Use trading amount for liquidity check
        if amounts is None:
            amounts = torch.ones_like(prices) * 50_000_000  # Default liquid
        
        # Iterate through days
        # decisions for day t are based on signal at t-1
        for t in range(n_days):
            day_close_prices = prices[:, t]
            day_open_prices = open_prices[:, t]
            
            # 1. Update Portfolio Value (Mark to Market using Close Price)
            # Value at end of day t (after potential trades at Open)
            # Note: We execute trades at Open, so efficient position for day t is the post-trade position.
            # But wait, we iterate t. First we trade at Open, then we hold till Close.
            
            # Check availability of previous signal (t-1)
            # If t=0, we can't trade based on prior signal.
            
            if t == 0:
                # Initial value
                port_value = cash
                portfolio_values.append(port_value)
                continue

            # 2. Execution Logic (At Open of Day t, based on Signal at t-1)
            # Signal available from yesterday
            prev_signals = signals[:, t-1]
            prev_amounts = amounts[:, t-1]
            
            # Liquidity check based on T-1 amount (since we trade at T Open)
            liquid_mask = prev_amounts > 10_000_000
            
            # Sell Step
            # Sell if signal < 0.85 (and we hold)
            # Or if stock became illiquid? (Maybe keep liquid check)
            for i in range(n_stocks):
                if positions[i] > 0:
                    # Sell condition: Factor < 0.85
                    # Also respect liquidity constraint? (Maybe forced sell if illiquid?)
                    # User only specified Factor condition, but good to keep liquidity check or forced exit.
                    # Current logic: Sell if signal < 0.85
                    
                    if prev_signals[i] < 0.85 or not liquid_mask[i]:
                        # Execute Sell at OPEN price
                        shares_sold = int(positions[i].item())
                        sell_price = day_open_prices[i].item()
                        sell_value = shares_sold * sell_price
                        
                        # Calculate costs
                        # Sell cost: Commission + Stamp Tax
                        cost = (sell_value * (self.commission_rate + self.stamp_tax_rate))
                        
                        cash += sell_value - cost
                        
                        # PnL accounting
                        pnl = (sell_price - entry_prices[i].item()) * shares_sold - cost
                        reason = '信号<0.85' if prev_signals[i] < 0.85 else '流动性不足'
                        
                        trade_log.append({
                            'day': t,
                            'date': dates[t] if dates else t,
                            'symbol': symbols[i] if symbols else f'Stock_{i}',
                            'action': 'SELL',
                            'shares': shares_sold,
                            'price': sell_price,
                            'amount': sell_value,
                            'cost': cost,
                            'pnl': pnl,
                            'reason': reason,
                            'signal': prev_signals[i].item(),
                            'cash_after': cash,
                        })
                        positions[i] = 0
                        entry_prices[i] = 0
            
            # Buy Step
            # Buy if signal > 0.85 (and we don't hold)
            # Note: check cash availability
            for i in range(n_stocks):
                if positions[i] == 0:
                    if prev_signals[i] > 0.85 and liquid_mask[i]:
                        # Execute Buy at OPEN price
                        buy_price = day_open_prices[i].item()
                        
                        # Position sizing: Max 10% of CURRENT portfolio value (approx)
                        # We use yesterday's close portfolio value or current cash + positions?
                        # Let's use current estimated value (Cash + Held Positions Value)
                        # Since we already sold, Cash is updated.
                        current_port_value = cash + (positions * day_open_prices).sum().item()
                        target_pos_value = current_port_value * 0.1
                        
                        shares_to_buy = int(target_pos_value / buy_price)
                        shares_to_buy = (shares_to_buy // self.lot_size) * self.lot_size
                        
                        if shares_to_buy >= self.lot_size:
                            buy_value = shares_to_buy * buy_price
                            cost = buy_value * self.commission_rate
                            
                            if cash >= buy_value + cost:
                                cash -= (buy_value + cost)
                                positions[i] = shares_to_buy
                                entry_prices[i] = buy_price
                                
                                trade_log.append({
                                    'day': t,
                                    'date': dates[t] if dates else t,
                                    'symbol': symbols[i] if symbols else f'Stock_{i}',
                                    'action': 'BUY',
                                    'shares': shares_to_buy,
                                    'price': buy_price,
                                    'amount': buy_value,
                                    'cost': cost,
                                    'pnl': 0.0,
                                    'reason': '信号>0.85',
                                    'signal': prev_signals[i].item(),
                                    'cash_after': cash,
                                })

            # End of trading logic for day t
            
            # Calculate EOD Portfolio Value (using Close prices)
            port_value = cash + (positions * day_close_prices).sum().item()
            portfolio_values.append(port_value)
        
        # Calculate metrics
        returns = torch.tensor(portfolio_values)
        if len(returns) > 1:
            daily_returns = (returns[1:] - returns[:-1]) / returns[:-1]
            total_return = (portfolio_values[-1] - self.initial_capital) / self.initial_capital
            
            # Max drawdown
            peak = returns[0]
            max_dd = 0.0
            for val in returns:
                if val > peak:
                    peak = val
                dd = (peak - val) / peak
                if dd > max_dd:
                    max_dd = dd
            
            # Annualized Sharpe (assuming daily returns)
            if daily_returns.std() > 0:
                sharpe = (daily_returns.mean() / daily_returns.std()) * (252 ** 0.5)
            else:
                sharpe = 0.0
        else:
            daily_returns = torch.tensor([])
            total_return = 0.0
            max_dd = 0.0
            sharpe = 0.0
        
        # Trade summary
        n_buys = sum(1 for t in trade_log if t['action'] == 'BUY')
        n_sells = sum(1 for t in trade_log if t['action'] == 'SELL')
        total_pnl = sum(t['pnl'] for t in trade_log if t['action'] == 'SELL')
        total_cost = sum(t['cost'] for t in trade_log)
        
        return {
            'initial_capital': self.initial_capital,
            'final_value': portfolio_values[-1] if portfolio_values else self.initial_capital,
            'total_return': total_return,
            'total_return_pct': total_return * 100,
            'max_drawdown': max_dd,
            'max_drawdown_pct': max_dd * 100,
            'sharpe_ratio': sharpe.item() if isinstance(sharpe, torch.Tensor) else sharpe,
            'portfolio_values': portfolio_values,
            'n_days': n_days,
            'trade_log': trade_log,
            'n_trades': n_buys + n_sells,
            'n_buys': n_buys,
            'n_sells': n_sells,
            'total_realized_pnl': total_pnl,
            'total_cost': total_cost,
        }
