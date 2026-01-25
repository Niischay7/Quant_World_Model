import numpy as np

class StochasticWorldModel:
    """
    Wraps a deterministic world model and adds noise
    to generate multiple plausible futures.
    """

    def __init__(self, base_model, noise_scale=0.5):
        self.base_model = base_model
        self.noise_scale = noise_scale

    def rollout(self, start_state, horizon, num_rollouts=50):
        """
        Returns a list of rollouts.
        Each rollout is a list of states of length = horizon.
        """
        rollouts = []

        for _ in range(num_rollouts):
            state = np.array(start_state, dtype=float)
            trajectory = []

            for _ in range(horizon):
                next_state = self.base_model.predict(state)

                # noise proportional to volatility (last state dim)
                vol = max(state[-1], 1e-4)
                noise = np.random.normal(
                    loc=0.0,
                    scale=self.noise_scale * vol,
                    size=len(state)
                )

                next_state = next_state + noise
                trajectory.append(next_state)
                state = next_state

            rollouts.append(trajectory)

        return rollouts
