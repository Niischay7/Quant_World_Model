# Quant World Models for Risk-Aware Trading

This project explores **model-based reinforcement learning ideas applied to quantitative trading**, with a focus on **world models, regime awareness, and tail-risk control**.  
We progressively evolve from a simple linear dynamics model to a **regime-conditioned, CVaR-aware MPC trading agent**, and study how each design choice affects robustness, drawdown, and stability.

---

## Core Idea

> Instead of directly learning a trading policy, we learn a **predictive world model of market dynamics** and use **Model Predictive Control (MPC)** to plan actions by simulating future trajectories.

This separation allows:
- interpretability of dynamics
- explicit risk control
- adaptation to non-stationary markets

---

## Project Structure

```
.
├── run.py                      # Main experiment runner (CLI-based)
├── planning/
│   └── mpc.py                  # MPC planner with CVaR risk
├── models/
│   ├── world_models.py         # V3: single linear world model
│   ├── world_models_v4.py      # V4: regime-conditioned model
│   └── regime_encoder.py       # Latent regime inference
├── features/
│   └── features.py             # Feature computation
├── evaluation/
│   ├── metric.py               # Sharpe, drawdown, turnover
│   └── plots.py                # PnL & position plots
├── configs/
│   ├── v1.yaml
│   ├── v2.yaml
│   ├── v3.yaml
│   └── v4.yaml                 # Final config (regimes + CVaR)
├── data/
│   └── prices.csv
└── results/
    └── figures/
```

---

## Model Evolution

### **V1 – Naive Baseline**
- Simple features
- No explicit dynamics modeling
- Used as a sanity baseline

---

### **V2 – Linear World Model**
- Learns linear dynamics:

$$s_{t+1} = A s_t$$

- MPC plans over imagined trajectories
- Introduces transaction costs

---

### **V3 – MPC with Global Dynamics**
- Single global linear world model
- MPC objective:

$$\text{Expected Return} - \lambda \cdot \text{Risk}$$

- Risk modeled using volatility
- Performs reasonably but is brittle under regime shifts

---

### **V4 – Latent Regimes + CVaR (Final Model)**

This is the **final and most important version**.

#### Latent Regimes
- Markets are non-stationary
- A rolling window encoder infers **soft latent regimes**
- Dynamics become regime-conditioned:

$$s_{t+1} = \sum_{k=1}^{K} z_k A_k s_t$$

where $z_k$ are soft regime weights and $A_k$ are regime-specific dynamics matrices.

This allows the model to adapt its predictions based on the inferred market regime.

#### CVaR Risk-Aware MPC
Instead of volatility, we penalize **tail risk** using CVaR:

- CVaR focuses on **worst-case losses**
- MPC objective becomes:

$$\text{Expected Return} - \lambda \cdot \text{CVaR}_\alpha - \text{Transaction Cost}$$

This makes planning explicitly **downside-risk aware**.

---

## Model Predictive Control (MPC)

At every timestep:
1. The world model imagines future trajectories
2. MPC evaluates actions (short / flat / long)
3. Only the **first action** is executed
4. The process repeats (receding horizon control)

This avoids future leakage and mirrors real control systems.

---

## Evaluation Metrics

We evaluate strategies using:

- **Final PnL** – overall profitability
- **Sharpe Ratio** – risk-adjusted return
- **Volatility** – return variability
- **Max Drawdown** – worst peak-to-trough loss
- **Turnover** – trading frequency

---

## Key Results

- **V3 vs V4 (without CVaR):**
  - Similar returns
  - V4 shows smoother behavior and slightly improved drawdown

- **V3 vs V4 (with CVaR):**
  - V3 becomes overly conservative
  - V4 maintains better performance
  - CVaR clearly separates robust models from brittle ones

> **Key insight:**  
> CVaR exposes weaknesses in models without regime awareness, while regime-conditioned models remain effective under tail-risk constraints.

---

## Running Experiments (CLI)

All experiments are run via YAML configuration files.

### Example:
```bash
python run.py --config configs/v4.yaml
```

### Available configs:
- `v1.yaml` – baseline
- `v2.yaml` – linear world model
- `v3.yaml` – MPC with global dynamics
- `v4.yaml` – latent regimes + CVaR (final)

---

## Output

Results are saved to:
```bash
results/figures/
```

Including:
- cumulative PnL plots
- position plots
- latent regime visualizations (V4)

---

## Key Takeaways

- World models provide a powerful abstraction for trading
- Regime conditioning improves robustness under non-stationarity
- CVaR is crucial for realistic risk-aware planning
- Architecture matters more than raw alpha at early stages

---

## Future Work

- Train regime encoder end-to-end
- Discrete regime modeling (HMM / Gumbel-softmax)
- Nonlinear world models
- Portfolio-level extension

---

## Final Note

This project emphasizes correct modeling, interpretability, and robustness, rather than short-term profitability.  
It serves as a strong foundation for further research in model-based RL for finance.
