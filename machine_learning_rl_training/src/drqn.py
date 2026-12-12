"""PyTorch DRQN with the original Boltzmann exploration and shared multi-driver policy."""

from collections import deque
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from machine_learning.src.recurrent_q_network import (
    RecurrentQNetwork,
    load_recurrent_q_network as load_recurrent_q_network,
    save_recurrent_q_network as save_recurrent_q_network,
)
from machine_learning_rl_training.src.EpisodeReplayBuffer import EpisodeReplayBuffer


class DRQN:
    def update_network(self, network, target, optimizer, replay, batch_size, n_step_update=1, sequence_length=None,
                       *, double_drqn=False, loss_fn='mse'):
        observations, actions, rewards, discounts, next_observations, mask = replay.sample(
            batch_size, sequence_length=sequence_length
        )
        with torch.no_grad():
            target_obs = torch.cat([observations[:, :n_step_update], next_observations], dim=1)
            target_q, _ = target(target_obs)
            next_q = target_q[:, -observations.shape[1]:]
            if double_drqn:
                online_q, _ = network(target_obs)
                next_actions = online_q[:, -observations.shape[1]:].argmax(dim=-1, keepdim=True)
                next_values = next_q.gather(-1, next_actions).squeeze(-1)
            else:
                next_values = next_q.max(dim=-1).values
            expected = rewards + discounts * next_values
        q_values, _ = network(observations)
        predicted = q_values.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        if loss_fn == 'huber':
            step_losses = nn.functional.smooth_l1_loss(predicted, expected, reduction='none')
        else:
            step_losses = (predicted - expected).square()
        loss = (step_losses * mask).sum() / mask.sum()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 10.0)
        optimizer.step()
        return loss.item()

    def choose_actions(self, network, observations, hidden=None, temperature=None, *, epsilon=None):
        with torch.inference_mode():
            q_values, next_hidden = network(torch.as_tensor(observations, dtype=torch.float32), hidden)
            if temperature is not None:
                actions = torch.distributions.Categorical(logits=q_values / temperature).sample()
            else:
                actions = q_values.argmax(dim=-1)
                if epsilon is not None:
                    explore = torch.rand(actions.shape, device=q_values.device) < epsilon
                    random_actions = torch.randint(q_values.shape[-1], actions.shape, device=q_values.device)
                    actions = torch.where(explore, random_actions, actions)
            return actions.numpy(), next_hidden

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
              sequence_length=None, lstm_hidden_size=None, boltzmann_exploration=True,
              epsilon_start=None, epsilon_end=0.05, double_drqn=False, loss_fn='mse'):
        if loss_fn not in ('mse', 'huber'):
            raise ValueError('Loss must be mse or huber.')
        if n_step_update < 1 or target_update_period < 1:
            raise ValueError('n_step_update and target_update_period must be positive.')
        if epsilon_start is not None:
            if boltzmann_exploration:
                raise ValueError('Select either Boltzmann or epsilon-greedy exploration.')
            if not 0 <= epsilon_end <= epsilon_start <= 1:
                raise ValueError('Epsilon must satisfy 0 <= epsilon_end <= epsilon_start <= 1.')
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

        def collect(random_actions=False, **exploration_options):
            nonlocal step, hidden
            if np.any(step.is_last()):
                step = train_env.reset()
                hidden = None
            observations = np.atleast_2d(step.observation)
            if random_actions:
                actions = np.random.randint(no_actions, size=no_drivers)
            else:
                actions, hidden = self.choose_actions(network, observations, hidden, **exploration_options)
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
            exploration_options = {}
            if boltzmann_exploration:
                exploration_options['temperature'] = 1.0 - 0.99 * (iteration - 1) / num_iterations
            elif epsilon_start is not None:
                progress = (iteration - 1) / max(num_iterations - 1, 1)
                exploration_options['epsilon'] = (1 - progress) * epsilon_start + progress * epsilon_end
            for _ in range(collect_steps_per_iteration):
                collect(**exploration_options)
            loss = self.update_network(
                network, target, optimizer, replay, batch_size,
                n_step_update=n_step_update, sequence_length=sequence_length, double_drqn=double_drqn, loss_fn=loss_fn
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
