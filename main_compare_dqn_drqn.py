"""Compare the race outcomes of the trained DQN and DRQN."""
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from machine_learning_rl_training.src.rl_environment_single_agent import RaceSimulation
from machine_learning_rl_training.src.rl_evaluate_policy import evaluate_races, _plot_smooth_density

race = "Spa_2019"
controlled_driver = "HAM"
vse_others = "supervised"
num_races = 1000
seed = 42


def main():
    root = Path(__file__).resolve().parent
    output = root / "machine_learning_rl_training" / "output"
    results = {}
    for agent, filename in (("DQN", "nn_reinforcement_dqn"), ("DRQN", "nn_reinforcement_drqn")):
        random.seed(seed)
        np.random.seed(seed)
        env = RaceSimulation(race_pars_file=f"pars_{race}.ini", mcs_pars_file="pars_mcs.ini",
                             use_prob_infl=True, create_rand_events=True,
                             vse_type=vse_others, controlled_driver=controlled_driver)
        print(f"Evaluating {agent}")
        results[agent] = evaluate_races(env, num_races, output / f"{filename}_{race}.pt",
                                        recurrent=(agent == "DRQN"), seed=seed)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    titles = ("Returns per race", "Positions finales", "Time per race")
    labels = ("Return", "Finishing Position", "Time (s)")
    for i, ax in enumerate(axes):
        lower_bounds = []
        upper_bounds = []
        for metrics in results.values():
            values = metrics[i]
            low, high = min(values), max(values)
            # Match scipy's default Scott bandwidth and include the Gaussian tails.
            bandwidth = np.std(values, ddof=1) * len(values) ** (-0.2) if len(values) > 1 else 0
            lower_bounds.append(low - 4 * bandwidth)
            upper_bounds.append(high + 4 * bandwidth)

        lower, upper = min(lower_bounds), max(upper_bounds)
        margin = 0.02 * (upper - lower) or 0.5
        bounds = (lower - margin, upper + margin)
        if i == 1:
            ax.set_xticks([position for position in range(1, env.race.no_drivers + 1)
                           if bounds[0] <= position <= bounds[1]])
        for agent, color in (("DQN", "tab:blue"), ("DRQN", "tab:orange")):
            values = results[agent][i]
            mean = np.mean(values)
            _plot_smooth_density(ax, values, x_bounds=bounds, color=color,
                                 label=f"{agent} (moy. {mean:.2f})")
            ax.axvline(mean, color=color, linestyle="--", linewidth=1.5)
        ax.autoscale(enable=True, axis="y")
        ax.set_ylim(bottom=0)
        ax.set(title=titles[i], xlabel=labels[i], ylabel="Density")
        ax.legend()

    fig.tight_layout()
    results_dir = root / "Results"
    results_dir.mkdir(exist_ok=True)
    fig.savefig(results_dir / "postproc_results_dqn_vs_drqn.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
