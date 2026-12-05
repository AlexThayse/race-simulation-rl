import numpy as np
import torch

class ReplayBuffer:
    def __init__(self, capacity, observation_size): # initialise le buffer avec sa capacité maximale et la taille d'une observation
        self.observations = np.empty((capacity, observation_size), dtype=np.float32) # tableau pour les observations S_t
        self.next_observations = np.empty_like(self.observations) # tableau pour les observations suivantes S_t+1
        self.actions = np.empty(capacity, dtype=np.int64) # une case par expérience pour l'action A_t
        self.rewards = np.empty(capacity, dtype=np.float32) # une case par expérience pour la récompense R_t+1
        self.discounts = np.empty(capacity, dtype=np.float32) # une case par expérience pour le facteur d’actualisation associé.
        self.capacity = capacity 
        self.size = 0 # aucune expérience n’a encore été ajoutée
        self.index = 0 # prochaine position où écrire ; quand le tampon est plein, cette position revient au début pour remplacer les anciennes expériences.

    def add(self, observation, action, reward, discount, next_observation):
        i = self.index
        self.observations[i] = observation
        self.next_observations[i] = next_observation
        self.actions[i] = action
        self.rewards[i] = reward
        self.discounts[i] = discount
        self.index = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        indices = np.random.randint(self.size, size=batch_size)
        return tuple(torch.from_numpy(array[indices]) for array in (self.observations, self.actions, self.rewards, self.discounts, self.next_observations))