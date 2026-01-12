import numpy as np

class MPCPlanner:
    # model predictive control for trading

    def __init__(self,world_model,horizon = 10,cost = 0.0005):
        self.world_model = world_model
        self.horizon = horizon
        self.cost = cost

    
    def evaluate_action(self,state,action,prev_position):
        #we need to rollout the world model and compute imagined PnL for a fixed action

        imagined_states = self.world_model.rollout(state,self.horizon)

        pnl = 0.0
        for s in imagined_states:
            r = s[0]
            pnl += action * r

        if action != prev_position:
            pnl -= self.cost
        return pnl

    def choose_action(self,state,prev_position):
        #we will choose the best action via MPC

        actions = [-1,0,1] 
        scores = {}
        for a in actions:
            scores[a] = self.evaluate_action(state,a,prev_position)

        best_action = max(scores,key=scores.get)
        return best_action, scores 