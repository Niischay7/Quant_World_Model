import yaml
from run import run_experiment

with open("configs/v1.yaml", "r") as f:
    config = yaml.safe_load(f)

run_experiment(config, name="V1 Deterministic MPC")
