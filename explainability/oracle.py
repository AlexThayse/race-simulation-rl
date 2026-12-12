"""Collect complete races or decision prefixes and label visited states with the DRQN."""
from dataclasses import dataclass
import random

import numpy as np
import torch


@dataclass
class Trajectory:
    states: np.ndarray
    laps: np.ndarray
    q: np.ndarray

    @property
    def labels(self):
        return self.q.argmax(axis=1)


def rollout(env, score, seed, tree=None, until=None):
    random.seed(int(seed))
    np.random.seed(int(seed))
    step = env.reset()
    hidden = None
    states, laps, values = [], [], []
    with torch.inference_mode():
        while not step.is_last():
            q, hidden = score.network(torch.from_numpy(step.observation), hidden)
            state = score.decode(step.observation)
            states.append(state)
            laps.append(env.race.cur_lap)
            values.append(q.numpy())
            if until == laps[-1]:
                break
            action = int(q.argmax()) if tree is None else int(tree.predict(state[None])[0])
            step = env.step(action)
    if until is not None and laps[-1] != until:
        raise ValueError(f'Tour {until} hors des décisions de cette course.')
    return Trajectory(np.array(states), np.array(laps), np.array(values))
