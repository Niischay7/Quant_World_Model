import numpy as np

class RegimeEncoder:
    def __init__(self, state_dim, window_size, num_regimes):
        self.state_dim = state_dim
        self.window_size = window_size
        self.num_regimes = num_regimes
        self.W = np.random.randn(state_dim * window_size, num_regimes)

    def infer(self, state_window):
        x = state_window.flatten()
        logits = x @ self.W
        exp = np.exp(logits - np.max(logits))
        return exp / exp.sum()
