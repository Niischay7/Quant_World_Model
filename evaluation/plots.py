import matplotlib.pyplot as plt
import os

def plot_pnl(pnl, save_path=None):
    plt.figure(figsize=(10, 4))
    plt.plot(pnl, label="Cumulative PnL")
    plt.title("Cumulative PnL")
    plt.xlabel("Time")
    plt.ylabel("PnL")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)

    plt.show()

def plot_positions(positions, save_path=None):
    plt.figure(figsize=(10, 2))
    plt.step(range(len(positions)), positions, where="post")
    plt.title("Position Over Time")
    plt.xlabel("Time")
    plt.ylabel("Position")
    plt.grid(True)
    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)

    plt.show()
