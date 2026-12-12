"""Entraîner les variantes DRQN de MODELS et les évaluer sur les mêmes courses."""

from dataclasses import asdict, dataclass, replace
from datetime import datetime
import json
from pathlib import Path
import pickle
import re

import numpy as np

import main_train_rl_agent_drqn as training
from main_compare_dqn_configs import compare_results, seed_run
from main_train_rl_agent_dqn import make_training_envs
from machine_learning.src.recurrent_q_network import save_recurrent_q_network
from machine_learning_rl_training.src.drqn import DRQN
from machine_learning_rl_training.src.rl_environment_single_agent import RaceSimulation
from machine_learning_rl_training.src.rl_evaluate_policy import evaluate_races


@dataclass(frozen=True)
class DRQNConfig:
    fc_layer_params: tuple = training.fc_layer_params
    lstm_hidden_size: int | None = training.lstm_hidden_size
    sequence_length: int | None = training.sequence_length  # None pour les épisodes complets.
    learning_rate: float = training.learning_rate
    gamma: float = training.gamma
    n_step_update: int = training.n_step_update
    double_drqn: bool = False
    loss_fn: str = "mse"
    target_update_period: int = training.target_update_period
    num_iterations: int = training.num_iterations
    boltzmann_exploration: bool = True
    epsilon_start: float | None = None
    epsilon_end: float = 0.05
    replay_buffer_max_length: int = training.replay_buffer_max_length
    initial_collect_steps: int = training.initial_collect_steps
    collect_steps_per_iteration: int = training.collect_steps_per_iteration
    batch_size: int = training.batch_size
    eval_interval: int = training.eval_interval
    num_eval_episodes: int = training.num_eval_episodes
    log_interval: int = training.log_interval


RUN_NAME = "Comparaison des architectures FC et LSTM"  # Laisser vide pour un dossier simplement horodaté.

BASE = DRQNConfig(
    num_iterations=2_000,
    target_update_period=250,
    learning_rate=3e-4,
    initial_collect_steps=200,
    boltzmann_exploration=True,
    n_step_update=1,
    loss_fn="huber",
    gamma=1.0,
    batch_size=128,
    collect_steps_per_iteration=1,
    sequence_length=16,
    fc_layer_params=(64, 64),
    lstm_hidden_size=64,
)
FC_ARCHITECTURES = ((64, 64), (64,), (64, 64, 64), (32, 32), (128, 128))
LSTM_HIDDEN_SIZES = (32, 64, 128)
MODELS = {
    f"fc_{'x'.join(str(width) for width in layers)}_lstm_{hidden_size}": replace(
        BASE, fc_layer_params=layers, lstm_hidden_size=hidden_size
    )
    for layers in FC_ARCHITECTURES
    for hidden_size in LSTM_HIDDEN_SIZES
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


def main():
    run_name = RUN_NAME.strip()
    folder_name = re.sub(r"[^\w-]+", "_", run_name).strip("_-")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_folder = f"{folder_name}_{timestamp}" if folder_name else timestamp
    output = Path(__file__).resolve().parent / "Results" / "drqn" / run_folder
    output.mkdir(parents=True)

    settings = dict(
        run_name=run_name,
        race=RACE,
        driver=DRIVER,
        mcs=MCS,
        train_opponents=TRAIN_OPPONENTS,
        test_opponents=TEST_OPPONENTS,
        train_seed=TRAIN_SEED,
        test_seed=TEST_SEED,
        test_races=TEST_RACES,
        models={name: asdict(config) for name, config in MODELS.items()},
    )
    (output / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    results = {}
    for name, config in MODELS.items():
        folder = output / name
        folder.mkdir()
        print(f"Entraînement de {name}")
        seed_run(TRAIN_SEED)
        train_env, eval_env = make_training_envs(RACE, MCS, TRAIN_OPPONENTS, DRIVER)
        network, steps, eval_returns, losses = DRQN().train(train_env, eval_env, **asdict(config))

        checkpoint = folder / "network.pt"
        save_recurrent_q_network(network, checkpoint)
        with (folder / "preprocessor.pkl").open("wb") as stream:
            pickle.dump(train_env.cat_preprocessor, stream)
        np.savez(folder / "training.npz", eval_steps=steps, eval_returns=eval_returns, losses=losses)

        seed_run(TEST_SEED)
        test_env = RaceSimulation(
            race_pars_file=f"pars_{RACE}.ini",
            mcs_pars_file=MCS,
            use_prob_infl=True,
            create_rand_events=True,
            vse_type=TEST_OPPONENTS,
            controlled_driver=DRIVER,
        )
        returns, positions, times = evaluate_races(test_env, TEST_RACES, checkpoint, recurrent=True, seed=TEST_SEED)
        results[name] = returns, positions, times
        np.savez(folder / "test.npz", returns=returns, positions=positions, times=times)

    compare_results(results, output, run_name)
    print(f"Résultats enregistrés dans {output}")


if __name__ == "__main__":
    main()
