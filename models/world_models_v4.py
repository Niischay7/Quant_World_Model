import numpy as np

class LinearWorldModelV4:
    def __init__(self, num_regimes):
        self.num_regimes = num_regimes
        self.As = [None] * num_regimes

    def fit(self, states, next_states, regime_weights):
        X = np.array(states)
        Y = np.array(next_states)

        ones = np.ones((X.shape[0], 1))
        X_aug = np.hstack((X, ones))

        for k in range(self.num_regimes):
            W = np.diag(regime_weights[:, k])
            Xw = W @ X_aug
            Yw = W @ Y
            A, _, _, _ = np.linalg.lstsq(Xw, Yw, rcond=None)
            self.As[k] = A

    def predict(self, state, regime_probs):
        x = np.append(state, 1.0)
        next_state = np.zeros_like(state)
        for k in range(self.num_regimes):
            next_state += regime_probs[k] * (x @ self.As[k])
        return next_state
