import numpy as np 

class LinearWorldModel:
    #learn market dynamics

    def __init__(self):
        self.A = None

    def fit(self, states, next_states):
        X = np.array(states)
        Y = np.array(next_states)

        ones = np.ones((X.shape[0], 1))
        X_aug = np.hstack((X, ones))

        self.A, _, _, _ = np.linalg.lstsq(X_aug, Y, rcond=None)

    def predict(self, state):
        x = np.append(state, 1.0)  
        return x @ self.A

    def rollout(self,start_state,horizon):
        states = []
        current_state = start_state.copy()
        for i in range(horizon):
            next_state =self.predict(current_state)
            states.append(next_state)
            current_state = next_state
        
        return states

    #market dynamics are approximately stable, noise averages out, we care about trajectory shapes,not exact values
