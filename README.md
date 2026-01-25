## Project Overview — Quant World Model (V1 → V3)

This project is an experimental journey into **model-based trading**, inspired by ideas from **reinforcement learning, control theory, and quantitative finance**.

Instead of directly predicting buy/sell signals, the core idea is:

> **Learn a simple model of market dynamics → imagine futures → plan actions using MPC → evaluate like a quant.**

The project is structured as **incremental versions (V1, V2, V3)**, where each version fixes a real limitation of the previous one.

---

## V1 — Deterministic MPC (Baseline)

**What it does**
- Learns a **linear world model** of market dynamics using least squares  
- Predicts the *next state* from the current state  
- Uses **Model Predictive Control (MPC)** to choose actions  
- Plans over a **single imagined future**

**State used**
- Recent returns  
- Rolling volatility  

**Limitations**
- Assumes the future is deterministic  
- Overconfident in a single predicted trajectory  
- Fragile to noise and regime changes  

**Takeaway**
> V1 works as a baseline but is overly optimistic — real markets don’t follow one clean future.

---

## V2 — Risk-Aware MPC

**What changed**
- Added a **risk penalty** (volatility) to the MPC objective  
- MPC now optimizes: reward − λ × risk


**What improved**
- Less aggressive trading  
- Transaction costs matter  
- Reduced overtrading  
- Slightly more realistic behavior  

**What’s still missing**
- Risk is still evaluated on **one imagined future**  
- Uncertainty is not modeled explicitly  

**Takeaway**
> V2 is more cautious than V1, but still trusts a single forecast too much.

---

## V3 — Stochastic MPC (Monte Carlo Rollouts)

**This is the major upgrade.**

**What changed**
- Wrapped the deterministic world model with **stochastic noise**  
- Generated **multiple plausible futures** from the same state  
- Evaluated each action across **many Monte Carlo rollouts**  
- Selected actions based on **expected performance under uncertainty**

**In simple words**
> Instead of asking *“Is this action good for one future?”*  
> V3 asks *“Is this action good on average across many possible futures?”*

**Why this matters**
- Markets are uncertain and branching (like chess)  
- Good strategies survive bad scenarios, not just good ones  
- This reduces tail risk and drawdowns  

---

## Results Summary (V2 vs V3)

| Version | Final PnL | Sharpe | Volatility | Max Drawdown | Turnover |
|-------|----------|--------|------------|--------------|----------|
| V2 (Risk-Aware) | -0.003 | ~0 | 0.065 | -0.75 | 1.23 |
| V3 (Stochastic) | **+0.020** | **> 0** | **0.056** | **-0.56** | **1.01** |

**Interpretation**
- V3 trades less  
- Drawdowns are significantly lower  
- Risk-adjusted performance improves  
- Behavior is slower, calmer, and more realistic  

> Boring trading is good trading.

---

## Plots

### V2 — Risk-Aware MPC
![V2 PnL](results/figures/V2_default_pnl.png)
![V2 Positions](results/figures/V2_default_default_positions.png)

---

### V3 — Stochastic MPC (Monte Carlo)
![V3 PnL](results/figures/V3_stochastic_pnl.png)
![V3 Positions](results/figures/V3_stochastic_positions.png)

You can clearly see:
- Reduced volatility  
- Fewer position flips  
- Smoother equity curve in V3  

---

## Project Structure 

- run.py → Core experiment engine
- runs/ → V1 / V2 / V3 experiment entry points
- models/ → Deterministic & stochastic world models
- planning/ → MPC and stochastic MPC planners
- evaluation/ → Metrics & plotting
- configs/ → YAML configs for reproducibility
- results/figures/ → Saved plots


---

## Key Learnings So Far

- Point predictions are fragile — planning under uncertainty matters  
- Risk penalties help, but **distributional thinking helps more**  
- Monte Carlo rollouts are a powerful and flexible tool  
- Good trading systems prioritize **survival over excitement**

---

## What’s Next

Possible future extensions:
- Hyperparameter sweeps (risk, noise, horizon)  
- Options pricing (Monte Carlo + Black–Scholes)  
- Non-linear world models  
- Streamlit dashboard  
- Logging & experiment comparison tables  

