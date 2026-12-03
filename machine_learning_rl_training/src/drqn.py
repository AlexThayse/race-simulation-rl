"""PyTorch DRQN with the original Boltzmann exploration and shared multi-driver policy."""

from collections import deque
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from machine_learning_rl_training.src.EpisodeReplayBuffer import EpisodeReplayBuffer


class RecurrentQNetwork(nn.Module):
    """Recurrent Q-network matching QNetwork's MLP layers followed by an LSTM head."""

    def __init__(self, observation_size, no_actions, hidden_sizes=(64, 64), lstm_hidden_size=None):
        super().__init__()
        self.no_actions = no_actions
        self.observation_size = observation_size
        self.hidden_sizes = tuple(hidden_sizes)
        fc_layers = []
        size = observation_size
        for hidden in self.hidden_sizes:
            layer = nn.Linear(size, hidden)
            nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
            nn.init.zeros_(layer.bias)
            fc_layers.extend([layer, nn.ReLU()])
            size = hidden
        self.fc = nn.Sequential(*fc_layers)
        self.lstm_hidden_size = size if lstm_hidden_size is None else lstm_hidden_size
        self.lstm = nn.LSTM(size, self.lstm_hidden_size, batch_first=True)
        self.output = nn.Linear(self.lstm_hidden_size, no_actions)
        nn.init.uniform_(self.output.weight, -0.03, 0.03)
        nn.init.constant_(self.output.bias, -0.2)

    def forward(self, observations, hidden=None):
        ndim = observations.ndim
        if ndim == 1:
            observations = observations.unsqueeze(0).unsqueeze(0)
        elif ndim == 2:
            observations = observations.unsqueeze(1)
        features = self.fc(observations)
        lstm_out, next_hidden = self.lstm(features, hidden)
        q_values = self.output(lstm_out)
        if ndim == 1:
            q_values = q_values.squeeze(0).squeeze(0)
        elif ndim == 2:
            q_values = q_values.squeeze(1)
        return q_values, next_hidden


def save_recurrent_q_network(network, path):
    """Save a RecurrentQNetwork checkpoint with architecture metadata."""
    torch.save(
        dict(
            observation_size=network.observation_size,
            no_actions=network.no_actions,
            hidden_sizes=network.hidden_sizes,
            lstm_hidden_size=network.lstm_hidden_size,
            state_dict=network.state_dict(),
        ),
        path,
    )


def load_recurrent_q_network(path):
    """Load a RecurrentQNetwork checkpoint in evaluation mode."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    network = RecurrentQNetwork(
        checkpoint['observation_size'],
        checkpoint['no_actions'],
        checkpoint['hidden_sizes'],
        checkpoint.get('lstm_hidden_size'),
    )
    network.load_state_dict(checkpoint['state_dict'])
    return network.eval()


class DRQN:
    def update_network(self, network, target, optimizer, replay, batch_size, n_step_update=1, sequence_length=None):
        observations, actions, rewards, discounts, next_observations, mask = replay.sample(
            batch_size, sequence_length=sequence_length
        )
        with torch.no_grad():
            target_obs = torch.cat([observations[:, :n_step_update], next_observations], dim=1)
            target_q, _ = target(target_obs)
            next_q = target_q[:, -observations.shape[1]:]
            expected = rewards + discounts * next_q.max(dim=-1).values
        q_values, _ = network(observations)
        predicted = q_values.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        loss = (((predicted - expected) ** 2) * mask).sum() / mask.sum()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 10.0)
        optimizer.step()
        return loss.item()

    def choose_actions(self, network, observations, hidden=None, temperature=None):
        with torch.inference_mode():
            q_values, next_hidden = network(torch.as_tensor(observations, dtype=torch.float32), hidden)
            if temperature is None:
                return q_values.argmax(dim=-1).numpy(), next_hidden
            return torch.distributions.Categorical(logits=q_values / temperature).sample().numpy(), next_hidden

    def compute_average_return(self, env, network, num_episodes):
        returns = []
        for _ in range(num_episodes):
            step = env.reset()
            hidden = None
            episode_return = 0.0
            while not np.any(step.is_last()):
                actions, hidden = self.choose_actions(network, step.observation, hidden)
                step = env.step(actions)
                episode_return += np.mean(step.reward)
            returns.append(episode_return)
        return float(np.mean(returns))

    def train(self, train_env, eval_env, num_iterations, replay_buffer_max_length, initial_collect_steps,
              collect_steps_per_iteration, fc_layer_params, batch_size, learning_rate, gamma,
              n_step_update, target_update_period, eval_interval, num_eval_episodes, log_interval,
              sequence_length=None, lstm_hidden_size=None):
        if n_step_update < 1 or target_update_period < 1:
            raise ValueError('n_step_update and target_update_period must be positive.')
        step = train_env.reset()
        observation_size = step.observation.shape[-1]
        no_actions = int(train_env.action_spec().maximum) + 1
        network = RecurrentQNetwork(observation_size, no_actions, fc_layer_params, lstm_hidden_size)
        target = deepcopy(network).eval()
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate, eps=1e-7)
        no_drivers = 1 if step.observation.ndim == 1 else step.observation.shape[0]
        replay = EpisodeReplayBuffer(replay_buffer_max_length * no_drivers)
        pending = [deque() for _ in range(no_drivers)]
        episode_buffers = [[] for _ in range(no_drivers)]
        hidden = None

        def collect(random_actions=False, temperature=1.0):
            nonlocal step, hidden
            if np.any(step.is_last()):
                step = train_env.reset()
                hidden = None
            observations = np.atleast_2d(step.observation)
            if random_actions:
                actions = np.random.randint(no_actions, size=no_drivers)
            else:
                actions, hidden = self.choose_actions(network, observations, hidden, temperature)
            following = train_env.step(int(actions[0]) if no_drivers == 1 else actions)
            next_observations = np.atleast_2d(following.observation)
            rewards = np.atleast_1d(following.reward)
            discounts = np.atleast_1d(following.discount)
            terminal = bool(np.any(following.is_last()))
            for i, queue in enumerate(pending):
                queue.append((observations[i].copy(), actions[i], rewards[i], discounts[i],
                              next_observations[i].copy()))
                while len(queue) >= n_step_update or (terminal and queue):
                    reward, discount = 0.0, 1.0
                    transitions = list(queue)[:n_step_update]
                    for item in transitions:
                        reward += discount * item[2]
                        discount *= gamma * item[3]
                    episode_buffers[i].append(
                        (queue[0][0], queue[0][1], reward, discount, transitions[-1][4])
                    )
                    queue.popleft()
                if terminal and episode_buffers[i]:
                    replay.add_episode(episode_buffers[i])
                    episode_buffers[i] = []
            if terminal:
                hidden = None
            step = following

        for _ in range(max(initial_collect_steps, n_step_update)):
            collect(random_actions=True)
        while len(replay) == 0 or not np.any(step.is_last()):
            collect(random_actions=True)

        eval_steps = [0]
        eval_returns = [self.compute_average_return(eval_env, network, num_eval_episodes)]
        losses = []
        print('INFO: Initial average return: %.3f' % eval_returns[0])
        for iteration in range(1, num_iterations + 1):
            temperature = 1.0 - 0.99 * (iteration - 1) / num_iterations
            for _ in range(collect_steps_per_iteration):
                collect(temperature=temperature)
            loss = self.update_network(
                network, target, optimizer, replay, batch_size,
                n_step_update=n_step_update, sequence_length=sequence_length
            )
            losses.append(loss)
            if iteration % target_update_period == 0:
                target.load_state_dict(network.state_dict())
            if iteration % log_interval == 0:
                print('INFO: Step %i, loss %.3f' % (iteration, loss))
            if iteration % eval_interval == 0:
                avg_return = self.compute_average_return(eval_env, network, num_eval_episodes)
                eval_steps.append(iteration)
                eval_returns.append(avg_return)
                print('INFO: Step %i, average return %.3f' % (iteration, avg_return))
        return network.eval(), eval_steps, eval_returns, losses
