import random 
import pandas as pd 
from features.features import compute_features
from env.trading_env import TradingEnv

df = pd.read_csv('data/prices.csv')
df = compute_features(df)

env = TradingEnv(df)

state = env.reset()

total_reward= 0

while True:
    action = random.choice([-1,0,1])
    next_state,reward,done = env.step(action)
    total_reward += reward
    state = next_state

    if done:
        break

print("Random Policy PnL:",total_reward)