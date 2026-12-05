import numpy as np
import torch
from collections import deque

class EpisodeReplayBuffer:
    """Replay buffer storing full episodes and sampling padded batches of sequences."""

    def __init__(self, capacity):
        self.episodes = deque()
        self.capacity = capacity
        self.size = 0

    def __len__(self):
        return len(self.episodes)

    def add_episode(self, transitions):
        if not transitions:
            return
        observations = np.asarray([t[0] for t in transitions], dtype=np.float32)
        actions = np.asarray([t[1] for t in transitions], dtype=np.int64)
        rewards = np.asarray([t[2] for t in transitions], dtype=np.float32)
        discounts = np.asarray([t[3] for t in transitions], dtype=np.float32)
        next_observations = np.asarray([t[4] for t in transitions], dtype=np.float32)
        self.episodes.append((observations, actions, rewards, discounts, next_observations))
        self.size += len(transitions)
        while self.size > self.capacity and len(self.episodes) > 1:
            removed = self.episodes.popleft()
            self.size -= len(removed[0])

    def sample(self, batch_size, sequence_length=None):
        indices = np.random.randint(len(self.episodes), size=batch_size)
        sampled = []
        for idx in indices:
            ep = self.episodes[idx]
            ep_len = len(ep[0])
            if sequence_length is not None and ep_len > sequence_length:
                start = np.random.randint(0, ep_len - sequence_length + 1)
                end = start + sequence_length
                ep = tuple(arr[start:end] for arr in ep)
            sampled.append(ep)

        lengths = [len(ep[0]) for ep in sampled]
        max_len = max(lengths)
        if min(lengths) == max_len:
            tensors = tuple(
                torch.from_numpy(np.stack([ep[k] for ep in sampled]))
                for k in range(5)
            )
            mask = torch.ones((batch_size, max_len), dtype=torch.float32)
            return tensors + (mask,)

        obs_dim = sampled[0][0].shape[-1]
        observations = np.zeros((batch_size, max_len, obs_dim), dtype=np.float32)
        actions = np.zeros((batch_size, max_len), dtype=np.int64)
        rewards = np.zeros((batch_size, max_len), dtype=np.float32)
        discounts = np.zeros((batch_size, max_len), dtype=np.float32)
        next_observations = np.zeros((batch_size, max_len, obs_dim), dtype=np.float32)
        mask = np.zeros((batch_size, max_len), dtype=np.float32)
        for b, (ep, ep_len) in enumerate(zip(sampled, lengths)):
            observations[b, :ep_len] = ep[0]
            actions[b, :ep_len] = ep[1]
            rewards[b, :ep_len] = ep[2]
            discounts[b, :ep_len] = ep[3]
            next_observations[b, :ep_len] = ep[4]
            mask[b, :ep_len] = 1.0
        return tuple(
            torch.from_numpy(arr)
            for arr in (observations, actions, rewards, discounts, next_observations, mask)
        )