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
        Evaluate strategy performance using factors
        
        Args:
            factors: Factor values (N_stocks x T_time)
            raw_data: Dict containing 'close', 'volume', 'amount' tensors
            target_ret: Forward returns (N_stocks x T_time)
            
        Returns:
            Tuple of (fitness_score, average_cumulative_return)
        """
        close = raw_data['close']
        amount = raw_data.get('amount', raw_data.get('volume', torch.ones_like(close)))
        
        # Generate trading signal from factors
        signal = torch.sigmoid(factors)
        
        # Filter by liquidity (use trading amount as proxy)
        # Require minimum daily trading amount of 10M RMB
        min_amount = 10_000_000.0
        is_liquid = (amount > min_amount).float()
        
        # Generate position: 1 if signal > threshold and liquid
        threshold = 0.7
        position = (signal > threshold).float() * is_liquid
        
        # Calculate turnover and trading costs
        prev_pos = torch.roll(position, 1, dims=1)
        prev_pos[:, 0] = 0
        
        # Position changes
        buy_signal = torch.relu(position - prev_pos)  # New buys
        sell_signal = torch.relu(prev_pos - position)  # Sells
        
        # Approximate trading amount
        trade_value = close * self.lot_size * 10  # Assume 10 lots per trade
        
        # Calculate costs
        buy_cost = self.calculate_buy_cost(trade_value * buy_signal)
        sell_cost = self.calculate_sell_cost(trade_value * sell_signal)
        total_cost = (buy_cost + sell_cost) / self.initial_capital
        
        # Calculate returns
        gross_pnl = position * target_ret
        net_pnl = gross_pnl - total_cost
        
        # Performance metrics
        cum_ret = net_pnl.sum(dim=1)
        
        # Penalize large drawdowns
        big_drawdowns = (net_pnl < -0.03).float().sum(dim=1)
        
        # Calculate score
        score = cum_ret - (big_drawdowns * 1.5)
        
        # Penalize inactive strategies
        activity = position.sum(dim=1)
        score = torch.where(activity < 10, torch.tensor(-5.0, device=score.device), score)
        
        final_fitness = torch.median(score)
        return final_fitness, cum_ret.mean().item()
    
    def run_backtest(self, signals: torch.Tensor, prices: torch.Tensor, 
                     amounts: torch.Tensor = None,
                     symbols: list = None, dates: list = None) -> dict:
        """
        Run a full backtest simulation
        
        Args:
            signals: Trading signals (N_stocks x T_time), values 0-1
            prices: Close prices (N_stocks x T_time)
            amounts: Trading amounts (N_stocks x T_time, optional)
            symbols: List of stock symbols (for trade log)
            dates: List of date timestamps (for trade log)
            
        Returns:
            Dict with backtest results including trade_log
        """
        n_stocks, n_days = prices.shape
        
        # Initialize portfolio state
        cash = self.initial_capital
        positions = torch.zeros(n_stocks)  # Shares held
        entry_prices = torch.zeros(n_stocks)  # Entry price for PnL tracking
        portfolio_values = []
        trade_log = []
        
        # Use trading amount for liquidity check
        if amounts is None:
            amounts = torch.ones_like(prices) * 50_000_000  # Default liquid
        
        for t in range(n_days):
            day_prices = prices[:, t]
            day_signals = signals[:, t]
            day_amounts = amounts[:, t]
            
            # Current portfolio value
            port_value = cash + (positions * day_prices).sum().item()
            portfolio_values.append(port_value)
            
            # Skip if first day (no previous signal to act on)
            if t == 0:
                continue
            
            # Determine target positions based on signals
            # Only consider liquid stocks
            liquid_mask = day_amounts > 10_000_000
            
            # Sell positions where signal dropped
            for i in range(n_stocks):
                if positions[i] > 0 and (day_signals[i] < 0.3 or not liquid_mask[i]):
                    # Sell all shares
                    shares_sold = int(positions[i].item())
                    sell_price = day_prices[i].item()
                    sell_value = positions[i] * day_prices[i]
                    cost = (sell_value * (self.commission_rate + self.stamp_tax_rate)).item()
                    cash += sell_value.item() - cost
                    pnl = (sell_price - entry_prices[i].item()) * shares_sold - cost
                    reason = '信号弱' if day_signals[i] < 0.3 else '流动性不足'
                    trade_log.append({
                        'day': t,
                        'date': dates[t] if dates else t,
                        'symbol': symbols[i] if symbols else f'Stock_{i}',
                        'action': 'SELL',
                        'shares': shares_sold,
                        'price': sell_price,
                        'amount': sell_value.item(),
                        'cost': cost,
                        'pnl': pnl,
                        'reason': reason,
                        'signal': day_signals[i].item(),
                        'cash_after': cash,
                    })
                    positions[i] = 0
                    entry_prices[i] = 0
            
            # Buy new positions where signal is strong
            for i in range(n_stocks):
                if positions[i] == 0 and day_signals[i] > 0.7 and liquid_mask[i]:
                    # Calculate position size (equal weight, max 5% per stock)
                    max_position_value = port_value * 0.05
                    shares_to_buy = int(max_position_value / day_prices[i].item())
                    shares_to_buy = (shares_to_buy // self.lot_size) * self.lot_size
                    
                    if shares_to_buy >= self.lot_size:
                        buy_value = shares_to_buy * day_prices[i].item()
                        cost = buy_value * self.commission_rate
                        
                        if cash >= buy_value + cost:
                            cash -= buy_value + cost
                            positions[i] = shares_to_buy
                            entry_prices[i] = day_prices[i]
                            trade_log.append({
                                'day': t,
                                'date': dates[t] if dates else t,
                                'symbol': symbols[i] if symbols else f'Stock_{i}',
                                'action': 'BUY',
                                'shares': shares_to_buy,
                                'price': day_prices[i].item(),
                                'amount': buy_value,
                                'cost': cost,
                                'pnl': 0.0,
                                'reason': '信号强',
                                'signal': day_signals[i].item(),
                                'cash_after': cash,
                            })
        
        # Final portfolio value
        final_value = cash + (positions * prices[:, -1]).sum().item()
        portfolio_values.append(final_value)
        
        # Calculate metrics
        returns = torch.tensor(portfolio_values)
        daily_returns = (returns[1:] - returns[:-1]) / returns[:-1]
        
        total_return = (final_value - self.initial_capital) / self.initial_capital
        
        # Max drawdown
        peak = returns[0]
        max_dd = 0.0
        for val in returns:
            if val > peak:
                peak = val
            dd = (peak - val) / peak
            if dd > max_dd:
                max_dd = dd
        
        # Sharpe ratio (annualized, assuming 252 trading days)
        if daily_returns.std() > 0:
            sharpe = (daily_returns.mean() / daily_returns.std()) * (252 ** 0.5)
        else:
            sharpe = 0.0
        
        # Trade summary
        n_buys = sum(1 for t in trade_log if t['action'] == 'BUY')
        n_sells = sum(1 for t in trade_log if t['action'] == 'SELL')
        total_pnl = sum(t['pnl'] for t in trade_log if t['action'] == 'SELL')
        total_cost = sum(t['cost'] for t in trade_log)
        
        return {
            'initial_capital': self.initial_capital,
            'final_value': final_value,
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
