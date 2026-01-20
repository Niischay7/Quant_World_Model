import numpy as np

def cumulative_pnl(returns):
    """
    Cumulative sum of returns.
    """
    return np.cumsum(returns)

def sharpe_ratio(returns, eps=1e-8):
    """
    Mean / Std of returns.
    """
    returns = np.array(returns)
    return np.mean(returns) / (np.std(returns) + eps)

def volatility(returns):
    """
    Standard deviation of returns.
    """
    returns = np.array(returns)
    return np.std(returns)

def max_drawdown(pnl_curve):
    """
    Maximum drawdown of cumulative PnL.
    """
    pnl = np.array(pnl_curve)
    peak = np.maximum.accumulate(pnl)
    drawdown = pnl - peak
    return np.min(drawdown)

def turnover(positions):
    """
    Average absolute change in position.
    """
    positions = np.array(positions)
    if len(positions) < 2:
        return 0.0
    return np.mean(np.abs(np.diff(positions)))
