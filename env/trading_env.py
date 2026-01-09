class TradingEnv:
    def __init__(self, df, cost=0.0005):
        self.df = df
        self.cost = cost
        self.reset()

    def reset(self):
        self.t = 3
        self.position = 0
        return self._get_state()

    def _get_state(self):
        return [
            self.df.loc[self.t-1, "return"],
            self.df.loc[self.t-2, "return"],
            self.df.loc[self.t-3, "return"],
            self.df.loc[self.t, "vol"],
        ]

    def step(self, action):
        reward = self.position * self.df.loc[self.t, "return"]

        if action != self.position:
            reward -= self.cost

        self.position = action
        self.t += 1

        done = self.t >= len(self.df) - 1
        return self._get_state(), reward, done
