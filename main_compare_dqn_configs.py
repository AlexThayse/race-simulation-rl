"""Entraîner les variantes de MODELS puis comparer leurs résultats sur les mêmes courses."""
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import json
from pathlib import Path
import pickle
import random
import re

import matplotlib.pyplot as plt
import numpy as np
import torch

import main_train_rl_agent_dqn as training
from machine_learning.src.q_network import save_q_network
from machine_learning_rl_training.src.dqn import DQN
from machine_learning_rl_training.src.rl_environment_single_agent import RaceSimulation
from machine_learning_rl_training.src.rl_evaluate_policy import evaluate_races, _plot_smooth_density


@dataclass(frozen=True)
class DQNConfig:
    fc_layer_params: tuple = training.fc_layer_params
    activation: str = "relu"  # relu, tanh, leaky_relu
    learning_rate: float = training.learning_rate
    adam_eps: float = 1e-7
    gamma: float = training.gamma
    n_step_update: int = training.n_step_update
    double_dqn: bool = False
    loss_fn: str = "mse"
    target_update_period: int = training.target_update_period
    temperature_start: float = 1.0
    temperature_end: float = 0.01
    exploration: str = "boltzmann"
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    num_iterations: int = training.num_iterations
    replay_buffer_max_length: int = training.replay_buffer_max_length
    initial_collect_steps: int = training.initial_collect_steps
    collect_steps_per_iteration: int = training.collect_steps_per_iteration
    batch_size: int = training.batch_size
    eval_interval: int = training.eval_interval
    num_eval_episodes: int = training.num_eval_episodes
    log_interval: int = training.log_interval


RUN_NAME = "Comparaison de la largeur et de la profondeur des réseaux"  # Laisser vide pour un dossier simplement horodaté.

BASE = DQNConfig(num_iterations=2_000, target_update_period=250, learning_rate=3e-4,
                 exploration="epsilon_greedy", n_step_update=1, double_dqn=True, loss_fn="mse", gamma=1.0,
                 initial_collect_steps=200, batch_size=64, collect_steps_per_iteration=1,
                 fc_layer_params=(64, 64))
MODELS = {
    "reseau_64": replace(BASE, fc_layer_params=(64,)),
    "reseau_32_32": replace(BASE, fc_layer_params=(32, 32)),
    "baseline_64_64": BASE,
    "reseau_128_128": replace(BASE, fc_layer_params=(128, 128)),
    "reseau_64_64_64": replace(BASE, fc_layer_params=(64, 64, 64)),
}

# Conditions communes à toutes les variantes.
RACE = training.race
DRIVER = training.controlled_driver
MCS = training.mcs_pars_file
TRAIN_OPPONENTS = training.vse_others
TEST_OPPONENTS = training.vse_others_postproc
TRAIN_SEED = 42
TEST_SEED = 10_000
TEST_RACES = training.num_races_postproc


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compare_results(results, output, run_name=""):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    if run_name:
        fig.suptitle(run_name)
    for index, (axis, title) in enumerate(zip(axes, ("Retour par course", "Position finale", "Temps de course (s)"))):
        samples = [metrics[index] for metrics in results.values()]
        bounds = []
        for values in samples:
            if len(values):
                width = np.std(values, ddof=1) * len(values) ** (-0.2) if len(values) > 1 else 0
                bounds.extend((min(values) - 4 * width, max(values) + 4 * width))
        axis.set(xlabel=title, ylabel="Densité")
        if not bounds:
            continue
        margin = 0.02 * (max(bounds) - min(bounds)) or 0.5
        limits = (min(bounds) - margin, max(bounds) + margin)
        for i, (name, values) in enumerate(zip(results, samples)):
            if len(values):
                mean = np.mean(values)
                color = f"C{i % 10}"
                _plot_smooth_density(axis, values, x_bounds=limits, color=color, label=f"{name} ({mean:.2f})")
                axis.axvline(mean, color=color, linestyle="--")
        # Le tracé de chaque densité fixe la borne basse et désactive l'échelle automatique.
        axis.autoscale(enable=True, axis="y")
        axis.margins(y=0.12)
        axis.set_ylim(bottom=0)
        axis.legend(title="Modèle (moyenne)", loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.savefig(output / "comparaison.png", dpi=150)
    plt.close(fig)


def main():
    run_name = RUN_NAME.strip()
    folder_name = re.sub(r"[^\w-]+", "_", run_name).strip("_-")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_folder = f"{folder_name}_{timestamp}" if folder_name else timestamp
    output = Path(__file__).resolve().parent / "Results" / "dqn" / run_folder
    output.mkdir(parents=True)
    results = {}
    settings = dict(run_name=run_name, race=RACE, driver=DRIVER, mcs=MCS, train_opponents=TRAIN_OPPONENTS,
                    test_opponents=TEST_OPPONENTS, train_seed=TRAIN_SEED, test_seed=TEST_SEED,
                    test_races=TEST_RACES, models={name: asdict(config) for name, config in MODELS.items()})
    (output / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    for name, config in MODELS.items():
        folder = output / name
        folder.mkdir()
        print(f"Entraînement de {name}")
        seed_run(TRAIN_SEED)
        train_env, eval_env = training.make_training_envs(RACE, MCS, TRAIN_OPPONENTS, DRIVER)
        network, steps, returns, losses = DQN().train(train_env, eval_env, **asdict(config))
        checkpoint = folder / "network.pt"
        save_q_network(network, checkpoint)
        with (folder / "preprocessor.pkl").open("wb") as stream:
            pickle.dump(train_env.cat_preprocessor, stream)
        np.savez(folder / "training.npz", eval_steps=steps, eval_returns=returns, losses=losses)
        seed_run(TEST_SEED)
        test_env = RaceSimulation(race_pars_file=f"pars_{RACE}.ini", mcs_pars_file=MCS,
                                  use_prob_infl=True, create_rand_events=True,
                                  vse_type=TEST_OPPONENTS, controlled_driver=DRIVER)
        metrics = evaluate_races(test_env, TEST_RACES, checkpoint, seed=TEST_SEED)
        results[name] = metrics
        np.savez(folder / "test.npz", returns=metrics[0], positions=metrics[1], times=metrics[2])
    compare_results(results, output, run_name)
    print(f"Résultats enregistrés dans {output}")


if __name__ == "__main__":
    main()
