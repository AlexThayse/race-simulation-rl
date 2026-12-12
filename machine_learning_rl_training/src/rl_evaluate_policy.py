"""
author:
André Thomaser

refactored by:
Alexander Heilmeier

date:
01.11.2020

.. description::
The functions in this file are related to the reinforcement learning (RL) approach taken to train a Virtual Strategy
Engineer (VSE) within the race simulation to make reasonable strategy decisions. The main script is located in
main_train_rl_agent_dqn.py.
"""

import random
from pathlib import Path

from machine_learning_rl_training.src.rl_environment_single_agent import RaceSimulation
import helper_funcs.src.progressbar
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from machine_learning.src.model_inference import ModelInterpreter


def _plot_smooth_density(ax, values, x_bounds=None, color="tab:blue", label=None):
    """Plot a smooth Gaussian KDE curve with a translucent fill under the curve."""
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        return

    data_min = float(np.min(data))
    data_max = float(np.max(data))
    if np.isclose(data_min, data_max):
        ax.axvline(data_min, color=color, linewidth=1.8, label=label)
        if x_bounds is not None:
            ax.set_xlim(*x_bounds)
        ax.set_ylim(bottom=0.0)
        return

    if x_bounds is None:
        pad = 0.05 * (data_max - data_min)
        x_low, x_high = data_min - pad, data_max + pad
    else:
        x_low, x_high = x_bounds

    x_grid = np.linspace(x_low, x_high, 400)
    density = gaussian_kde(data)(x_grid)

    ax.plot(x_grid, density, color=color, linewidth=1.5, label=label)
    ax.fill_between(x_grid, density, color=color, alpha=0.25)
    ax.set_xlim(x_low, x_high)
    ax.set_ylim(bottom=0.0)


def evaluate_races(py_env, num_races, model_path, vse_others=None, recurrent=False, seed=None):
    if vse_others is not None:
        py_env.vse_type = vse_others
    else:
        vse_others = py_env.vse_type

    # initialize q-network
    if recurrent:
        import torch
        from machine_learning.src.recurrent_q_network import load_recurrent_q_network
        recurrent_net = load_recurrent_q_network(model_path)
    else:
        q_net_lite = {"interpreter": ModelInterpreter(model_path=model_path)}
        q_net_lite["interpreter"].allocate_tensors()
        q_net_lite["input_index"] = q_net_lite["interpreter"].get_input_details()[0]['index']
        q_net_lite["output_index"] = q_net_lite["interpreter"].get_output_details()[0]['index']

    fcy_returns = []
    nofcy_returns = []
    fcy_final_positions = []
    nofcy_final_positions = []

    print('INFO: Evaluating reinforcement VSE by average returns and positions over %i races against %s VSE...'
          % (num_races, vse_others))

    all_returns = []
    all_positions = []
    all_race_times = []

    for i in range(num_races):
        if seed is not None:
            random.seed(seed + i)
            np.random.seed(seed + i)
        time_step = py_env.reset()
        episode_return = 0.0
        hidden = None

        while not time_step.is_last():
            if recurrent:
                with torch.inference_mode():
                    q_values, hidden = recurrent_net(
                        torch.as_tensor(time_step.observation, dtype=torch.float32), hidden
                    )
                    action_q = int(q_values.argmax(dim=-1).item())
            else:
                # set NN input
                q_net_lite["interpreter"].set_tensor(
                    q_net_lite["input_index"], np.expand_dims(time_step.observation, axis=0))

                # invoke NN
                q_net_lite["interpreter"].invoke()

                # fetch NN output
                action_q = q_net_lite["interpreter"].get_tensor(q_net_lite["output_index"])[0].argmax()

            time_step = py_env.step(action_q)
            episode_return += time_step.reward

        final_position = py_env.race.positions[py_env.race.get_last_compl_lap(py_env.idx_driver), py_env.idx_driver]
        all_returns.append(float(episode_return))
        all_positions.append((float(final_position)))

        completed_lap = py_env.race.get_last_compl_lap(idx=py_env.idx_driver)
        race_time = float(py_env.race.racetimes[completed_lap, py_env.idx_driver])
        all_race_times.append(race_time)

        if not py_env.race.fcy_data['phases']:
            nofcy_returns.append(episode_return)
            nofcy_final_positions.append(final_position)
        else:
            fcy_returns.append(episode_return)
            fcy_final_positions.append(final_position)

        helper_funcs.src.progressbar.progressbar(i=i + 1, i_total=num_races, prefix='INFO: Progress:')

    print('RESULT: Average return (total): %.3f (FCY: %.3f, no FCY: %.3f),'
          ' average position (total): %.1f (FCY: %.1f, no FCY: %.1f),'
          ' FCY races: %i, no FCY races: %i'
          % (float(np.mean(fcy_returns + nofcy_returns)),
             float(np.mean(fcy_returns)),
             float(np.mean(nofcy_returns)),
             float(np.mean(fcy_final_positions + nofcy_final_positions)),
             float(np.mean(fcy_final_positions)),
             float(np.mean(nofcy_final_positions)),
             len(fcy_returns),
             len(nofcy_returns)))

    return all_returns, all_positions, all_race_times


def print_returns_positions(py_env: RaceSimulation,
                            num_races: int,
                            model_path: str,
                            vse_others: str = None,
                            recurrent: bool = False,
                            plot_path: str | Path | None = None):
    """
    Calculate returns and final positions with a PyTorch or TFLite q-network over num_races episodes
    and distinguishes the returns and positions of races with FCY phases and races without FCY phases.

    vse_others: set VSE type of other drivers -> "supervised" or "reinforcement" or "basestrategy" or "realstrategy"
    plot_path: optional output path, defaults to the DQN or DRQN plot in the project's Results directory
    """

    all_returns, all_positions, all_race_times = evaluate_races(
        py_env, num_races, model_path, vse_others, recurrent)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    _plot_smooth_density(axes[0], all_returns)
    axes[0].set_title("Returns per race")
    axes[0].set_xlabel("Return")
    axes[0].set_ylabel("Density")

    no_drivers = py_env.race.no_drivers
    _plot_smooth_density(axes[1], all_positions, x_bounds=(1, no_drivers))
    axes[1].set_title("Positions finales")
    axes[1].set_xlabel("Finishing Position")
    axes[1].set_ylabel("Density")
    axes[1].set_xticks(range(1, no_drivers + 1))

    _plot_smooth_density(axes[2], all_race_times)
    axes[2].set_title("Time per race")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Density")

    fig.tight_layout()
    if plot_path is None:
        results_dir = Path(__file__).resolve().parents[2] / "Results"
        results_dir.mkdir(exist_ok=True)
        filename = "postproc_results_drqn.png" if recurrent else "postproc_results_dqn.png"
        plot_path = results_dir / filename
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
