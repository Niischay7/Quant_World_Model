import yaml

from run import run_experiment
from models.stochastic_world_model import StochasticWorldModel
from planning.stochastic_mpc import StochasticMPCPlanner


with open("configs/v3.yaml", "r") as f:
    config = yaml.safe_load(f)


def stochastic_runner(config):
    """
    Custom runner that swaps deterministic MPC
    with stochastic MPC.
    """

    def planner_factory(world_model):
        stoch_wm = StochasticWorldModel(
            world_model,
            noise_scale=config["noise_scale"]
        )

        return StochasticMPCPlanner(
            stoch_wm,
            horizon=config["horizon"],
            cost=config["transaction_cost"],
            num_rollouts=config["num_rollouts"]
        )

    return planner_factory


# Monkey-patch pattern (clean & explicit)
run_experiment(
    config,
    name="V3_stochastic",
    planner_factory=stochastic_runner(config)
)
