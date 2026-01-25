import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import yaml



from features.features import compute_features
from models.world_models import LinearWorldModel        # V3
from models.world_models_v4 import LinearWorldModelV4  # V4
from models.regime_encoder import RegimeEncoder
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

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Quant World Model experiments via YAML config"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment config YAML (e.g., configs/v4.yaml)"
    )
    return parser.parse_args()

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def run_experiment(config, name="Experiment", planner_factory=None):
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

    use_regimes = config.get("use_regimes", False)

    # ----------------------------
    # World model (V3 or V4)
    # ----------------------------
    if not use_regimes:
        # -------- V3 --------
        wm = LinearWorldModel()
        wm.fit(states, next_states)
        regime_encoder = None
        WINDOW = None
        NUM_REGIMES = None

    else:
        # -------- V4 --------
        STATE_DIM = states.shape[1]
        WINDOW = 10
        NUM_REGIMES = 3

        regime_encoder = RegimeEncoder(
            state_dim=STATE_DIM,
            window_size=WINDOW,
            num_regimes=NUM_REGIMES
        )

        wm = LinearWorldModelV4(NUM_REGIMES)

        train_states = []
        train_next_states = []
        regime_weights = []

        for t in range(WINDOW, len(states) - 1):
            z = regime_encoder.infer(states[t - WINDOW:t])
            train_states.append(states[t])
            train_next_states.append(states[t + 1])
            regime_weights.append(z)

        wm.fit(
            np.array(train_states),
            np.array(train_next_states),
            np.array(regime_weights)
        )

    print("World model trained.")

    # ----------------------------
    # Sanity check (SAFE)
    # ----------------------------
    idx = config["start_index"]
    print("\nSanity check:")
    print("True next state:     ", next_states[idx])

    if regime_encoder is not None:
        z = regime_encoder.infer(states[idx - WINDOW:idx])
        print("Predicted next state:", wm.predict(states[idx], z))
    else:
        print("Predicted next state:", wm.predict(states[idx]))

    # ----------------------------
    # MPC Planner
    # ----------------------------
    if planner_factory is None:
        planner = MPCPlanner(
            wm,
            horizon=config["horizon"],
            cost=config["transaction_cost"],
            regime_encoder=regime_encoder,
            window=WINDOW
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
    # Regime plot (ONLY for V4)
    # ----------------------------
    if regime_encoder is not None:
        regime_probs = []
        for t in range(WINDOW, len(states)):
            z = regime_encoder.infer(states[t - WINDOW:t])
            regime_probs.append(z)

        regime_probs = np.array(regime_probs)
        vol_series = states[WINDOW:, 3]

        plt.figure(figsize=(12, 6))
        for k in range(NUM_REGIMES):
            plt.plot(regime_probs[:, k], label=f"Regime {k}")

        plt.plot(
            vol_series / vol_series.max(),
            linestyle="--",
            color="black",
            alpha=0.6,
            label="Normalized Volatility"
        )

        plt.title("Latent Regime Probabilities vs Volatility")
        plt.xlabel("Time")
        plt.ylabel("Probability")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/figures/{name}_regimes.png")
        plt.show()

    # ----------------------------
    # Plots
    # ----------------------------
    plot_pnl(pnls, save_path=f"results/figures/{name}_pnl.png")
    plot_positions(positions, save_path=f"results/figures/{name}_positions.png")

    return {
        "final_pnl": total_pnl,
        "sharpe": sharpe_ratio(returns),
        "volatility": volatility(returns),
        "drawdown": max_drawdown(pnls),
        "turnover": turnover(positions),
        "pnls": pnls,          
    }


if __name__ == "__main__":

    args = parse_args()
    cfg = load_config(args.config)

    use_regimes = cfg["world_model"]["type"] == "linear_regime"

    config = {
        "start_index": cfg["data"]["start_index"],
        "horizon": cfg["mpc"]["horizon"],
        "transaction_cost": cfg["mpc"]["transaction_cost"],
        "risk_lambda": cfg["risk"]["lambda"],
        "use_regimes": use_regimes
    }

    run_experiment(
        config,
        name=cfg["experiment"]["name"]
    )




# -------------------------------------------------
# V3 vs V4 Cumulative PnL Comparison
# -------------------------------------------------
# plt.figure(figsize=(10, 5))

# # plt.plot(res_v3["pnls"], label="V3 Baseline", linewidth=2)
# # plt.plot(res_v4["pnls"], label="V4 Latent Regimes", linewidth=2)

# plt.axhline(0, color="black", linestyle="--", alpha=0.5)

# plt.title("Cumulative PnL: V3 vs V4")
# plt.xlabel("Time")
# plt.ylabel("Cumulative PnL")
# plt.legend()
# plt.grid(alpha=0.3)

# plt.tight_layout()
# plt.savefig("results/figures/V3_vs_V4_cumulative_pnl.png")
# plt.show()


