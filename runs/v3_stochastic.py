from run import run_experiment
from models.stochastic_world_model import StochasticWorldModel
from planning.stochastic_mpc import StochasticMPCPlanner

config = {
    "horizon": 10,
    "transaction_cost": 0.0005,
    "risk_lambda": 1.0,
    "num_rollouts": 50,
    "noise_scale": 0.5,
}

run_experiment(
    config,
    name="V3 Stochastic MPC",
    planner_type="stochastic"
)
