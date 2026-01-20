import numpy as np

class MPCPlanner:
    """
    Model Predictive Control planner with
    transaction costs and risk penalty.
    """

    def __init__(self, world_model, horizon=10, cost=0.0005):
        self.world_model = world_model
        self.horizon = horizon
        self.cost = cost

    def evaluate_action(self, state, action, prev_position, risk_lambda=0.5):
        """
        Imagined score = expected return - risk penalty - transaction cost
        """
        imagined_states = self.world_model.rollout(state, self.horizon)

        exp_ret = 0.0
        risk = 0.0

        for s in imagined_states:
            r = s[0]   # predicted return
            vol = s[3] # predicted volatility

            exp_ret += action * r
            risk += vol

        score = exp_ret - risk_lambda * risk

        # transaction cost for changing position
        if action != prev_position:
            score -= self.cost

        return score

    def choose_action(self, state, prev_position, risk_lambda=0.5):
        actions = [-1, 0, 1]
        scores = {}

        for a in actions:
            scores[a] = self.evaluate_action(state, a, prev_position, risk_lambda)

        best_action = max(scores, key=scores.get)
        return best_action, scores
