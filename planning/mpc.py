import numpy as np

class MPCPlanner:
    """
    Model Predictive Control planner with
    transaction costs and risk penalty.
    """

    def __init__(self, world_model, horizon=10, cost=0.0005, regime_encoder=None, window=None):
        self.world_model = world_model
        self.horizon = horizon
        self.cost = cost
        self.regime_encoder = regime_encoder
        self.window = window
        self.state_buffer = []


    def evaluate_action(self, state, action, prev_position, z, risk_lambda=0.5):
        """
        Imagined score = expected return - CVaR risk penalty - transaction cost
        """

        # ----------------------------
        # Generate imagined trajectory
        # ----------------------------
        if not hasattr(self.world_model, "num_regimes"):
            # V3 world model
            imagined_states = self.world_model.rollout(state, self.horizon)
        else:
            # V4 world model
            imagined_states = []
            current_state = state.copy()

            if z is None:
                z = np.ones(self.world_model.num_regimes) / self.world_model.num_regimes

            for _ in range(self.horizon):
                next_state = self.world_model.predict(current_state, z)
                imagined_states.append(next_state)
                current_state = next_state

        # ----------------------------
        # Compute expected return & CVaR
        # ----------------------------
        pnls = []
        exp_ret = 0.0

        for s in imagined_states:
            r = s[0]          # predicted return
            pnl = action * r
            exp_ret += pnl
            pnls.append(pnl)

        pnls = np.array(pnls)

        # ---- CVaR (tail risk) ----
        alpha = 0.2  # worst 20%
        pnls_sorted = np.sort(pnls)
        k = max(1, int(alpha * len(pnls_sorted)))
        cvar = np.mean(pnls_sorted[:k])

        # ----------------------------
        # Final score
        # ----------------------------
        score = exp_ret - risk_lambda * abs(cvar)

        if action != prev_position:
            score -= self.cost

        return score


    def choose_action(self, state, prev_position, risk_lambda=0.5):

        # keep rolling state history
        self.state_buffer.append(state)
        if self.window is not None and len(self.state_buffer) > self.window:
            self.state_buffer.pop(0)

        # infer regime if possible
        if self.regime_encoder is not None and len(self.state_buffer) == self.window:
            z = self.regime_encoder.infer(np.array(self.state_buffer))
        else:
            z = None

        actions = [-1, 0, 1]
        scores = {}


        for a in actions:
            scores[a] = self.evaluate_action(state, a, prev_position, z, risk_lambda)

        best_action = max(scores, key=scores.get)
        return best_action, scores
