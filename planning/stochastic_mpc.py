import numpy as np

class StochasticMPCPlanner:
    """
    MPC planner that evaluates actions using
    Monte Carlo rollouts from a stochastic world model.
    """

    def __init__(self, world_model, horizon=10, cost=0.0005, num_rollouts=50):
        self.world_model = world_model
        self.horizon = horizon
        self.cost = cost
        self.num_rollouts = num_rollouts

    def evaluate_action(self, state, action, prev_position, risk_lambda=0.5):
        rollouts = self.world_model.rollout(
            state,
            self.horizon,
            self.num_rollouts
        )

        scores = []

        for traj in rollouts:
            pnl = 0.0
            risk = 0.0

            for s in traj:
                r = s[0]     # return
                vol = s[3]   # volatility

                pnl += action * r
                risk += vol

            scores.append(pnl - risk_lambda * risk)

        expected_score = np.mean(scores)

        if action != prev_position:
            expected_score -= self.cost

        return expected_score

    def choose_action(self, state, prev_position, risk_lambda=0.5):
        actions = [-1, 0, 1]
        scores = {}

        for a in actions:
            scores[a] = self.evaluate_action(
                state, a, prev_position, risk_lambda
            )

        best_action = max(scores, key=scores.get)
        return best_action, scores
