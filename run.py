import random 
import numpy as np
import pandas as pd 

from features.features import compute_features
from env.trading_env import TradingEnv
from models.world_models import LinearWorldModel
from planning.mpc import MPCPlanner

from evaluation.metric import (
    sharpe_ratio,
    volatility,
    max_drawdown,
    turnover
)

from evaluation.plots import (
    plot_pnl,
    plot_positions
)

def run_experiment(config, name="Experiment",planner_factory=None):
    print(f"\n=== Running {name} ===")

    # ----------------------------
    # Load & preprocess data
    # ----------------------------
    df = pd.read_csv("data/prices.csv")
    df = compute_features(df)

    states = []
    next_states = []

    for i in range(len(df) - 4):
        s_t = [
            df.loc[i, "return"],
            df.loc[i + 1, "return"],
            df.loc[i + 2, "return"],
            df.loc[i + 3, "vol"],
        ]

        s_next = [
            df.loc[i + 1, "return"],
            df.loc[i + 2, "return"],
            df.loc[i + 3, "return"],
            df.loc[i + 4, "vol"],
        ]

        states.append(s_t)
        next_states.append(s_next)

    states = np.array(states)
    next_states = np.array(next_states)

    # ----------------------------
    # Train world model
    # ----------------------------
    wm = LinearWorldModel()
    wm.fit(states, next_states)

    print("World model trained.")

    # ----------------------------
    # Sanity check
    # ----------------------------
    idx = config["start_index"]
    print("\nSanity check:")
    print("True next state:     ", next_states[idx])
    print("Predicted next state:", wm.predict(states[idx]))

    # ----------------------------
    # MPC Planner
    # ----------------------------
    if planner_factory is None:
        planner = MPCPlanner(
            wm,
            horizon=config["horizon"],
            cost=config["transaction_cost"]
        )
    else:
        planner = planner_factory(wm)


    # ----------------------------
    # Backtest loop
    # ----------------------------
    position = 0
    total_pnl = 0.0

    pnls = []
    returns = []
    positions = []

    for t in range(config["start_index"], len(states) - 1):
        state = states[t]

        action, _ = planner.choose_action(
            state,
            position,
            risk_lambda=config["risk_lambda"]
        )

        realized_return = next_states[t][0]
        pnl = position * realized_return

        if action != position:
            pnl -= planner.cost

        total_pnl += pnl

        pnls.append(total_pnl)
        returns.append(pnl)
        positions.append(position)

        position = action

    # ----------------------------
    # Evaluation
    # ----------------------------
    print("\nMPC Backtest Complete")
    print("Final PnL:", total_pnl)

    print("\nEvaluation Metrics")
    print("------------------")
    print("Sharpe Ratio:", sharpe_ratio(returns))
    print("Volatility:", volatility(returns))
    print("Max Drawdown:", max_drawdown(pnls))
    print("Turnover:", turnover(positions))

    # ----------------------------
    # Plots (saved & shown)
    # ----------------------------
    plot_pnl(pnls, save_path=f"results/figures/{name}_pnl.png")
    plot_positions(positions, save_path=f"results/figures/{name}_positions.png")

    return {
        "final_pnl": total_pnl,
        "sharpe": sharpe_ratio(returns),
        "volatility": volatility(returns),
        "drawdown": max_drawdown(pnls),
        "turnover": turnover(positions),
    }


# -------------------------------------------------
# Allow run.py to be executed directly
# -------------------------------------------------
if __name__ == "__main__":
    default_config = {
        "start_index": 100,
        "horizon": 10,
        "transaction_cost": 0.0005,
        "risk_lambda": 0.5,
    }

    run_experiment(default_config, name="V2_default")
