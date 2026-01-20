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


df = pd.read_csv('data/prices.csv')
df = compute_features(df)

states = []
next_states = []

for i in range(len(df) - 4):
    s_t = [
        df.loc[i, "return"],
        df.loc[i+1, "return"],
        df.loc[i+2, "return"],
        df.loc[i+3, "vol"],
    ]

    s_next = [
        df.loc[i+1, "return"],
        df.loc[i+2, "return"],
        df.loc[i+3, "return"],
        df.loc[i+4, "vol"],
    ]

    states.append(s_t)
    next_states.append(s_next)

states = np.array(states)
next_states = np.array(next_states)

wm = LinearWorldModel()
wm.fit(states, next_states)

print("World model trained.")

idx = 100
true_next = next_states[idx]
pred_next = wm.predict(states[idx])

print("\nSanity check:")
print("True next state:     ", true_next)
print("Predicted next state:", pred_next)

start_state = states[100]
horizon = 10

imagined_states = wm.rollout(start_state, horizon)

print("\nMulti-step rollout:")
for i, s in enumerate(imagined_states):
    print(f"Step {i+1}: {s}")

# planner = MPCPlanner(wm,horizon = 10)

# test_state = states[100]
# best_action,scores = planner.choose_action(test_state)

# print("\nMPC decision:")
# print("Action scores:", scores)
# print("Chosen action:", best_action)


planner = MPCPlanner(wm, horizon=10, cost=0.0005)

position = 0
total_pnl = 0.0
pnls = []
returns = []
positions = []


for t in range(100, len(states) - 1):
    state = states[t]

    action, scores = planner.choose_action(state, position, risk_lambda=0.5)

    realized_return = next_states[t][0]
    pnl = position * realized_return

    if action != position:
        pnl -= planner.cost

    total_pnl += pnl
    pnls.append(total_pnl)

    returns.append(pnl)
    positions.append(position)

    position = action


print("\nMPC Backtest Complete")
print("Final PnL:", total_pnl)


print("\nEvaluation Metrics")
print("------------------")
print("Sharpe Ratio:", sharpe_ratio(returns))
print("Volatility:", volatility(returns))
print("Max Drawdown:", max_drawdown(pnls))
print("Turnover:", turnover(positions))

plot_pnl(pnls, save_path="results/figures/v2_pnl.png")
plot_positions(positions, save_path="results/figures/v2_positions.png")


