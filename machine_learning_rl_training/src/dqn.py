"""PyTorch DQN with configurable exploration and shared multi-driver policy."""

from collections import deque
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from machine_learning.src.q_network import QNetwork
from machine_learning_rl_training.src.ReplayBuffer import ReplayBuffer

class DQN:
    def update_network(self, network, target, optimizer, replay, batch_size, *, double_dqn=False, loss_fn='mse'):
        observations, actions, rewards, discounts, next_observations = replay.sample(batch_size)
        with torch.no_grad():
            target_values = target(next_observations)
            if double_dqn:
                next_actions = network(next_observations).argmax(dim=1, keepdim=True)
                next_values = target_values.gather(1, next_actions).squeeze(1)
            else:
                next_values = target_values.max(dim=1).values
            expected = rewards + discounts * next_values
        predicted = network(observations).gather(1, actions[:, None]).squeeze(1)
        if loss_fn == 'huber':
            loss = nn.functional.smooth_l1_loss(predicted, expected)
        else:
            loss = nn.functional.mse_loss(predicted, expected)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()


    def choose_actions(self, network, observations, temperature=None, *, epsilon=None):
        with torch.inference_mode():
            q_values = network(torch.as_tensor(observations, dtype=torch.float32))
            if temperature is not None:
                return torch.distributions.Categorical(logits=q_values / temperature).sample().numpy()

            greedy_actions = q_values.argmax(dim=-1)
            if epsilon is None:
                return greedy_actions.numpy()
            explore = torch.rand(greedy_actions.shape, device=q_values.device) < epsilon
            random_actions = torch.randint_like(greedy_actions, q_values.shape[-1])
            return torch.where(explore, random_actions, greedy_actions).numpy()


    def compute_average_return(self, env, network, num_episodes): # évalue le retour moyen du network sur plusieurs courses
        returns = []
        for _ in range(num_episodes):
            step = env.reset() # démarre une nouvelle course et récupère son observation initiale.
            episode_return = 0.0 
            while not np.any(step.is_last()):
                step = env.step(self.choose_actions(network, step.observation)) # choisit l’action avec le réseau, puis l’applique à l’environnement pour avancer la course.
                episode_return += np.mean(step.reward) # ajoute la récompense du pas au retour total, en faisant la moyenne des récompenses si plusieurs pilotes sont évalués simultanément.
            returns.append(episode_return)
        return float(np.mean(returns)) # renvoie la moyenne des retours obtenus sur toutes les courses.


    def train(self, train_env, eval_env, num_iterations, replay_buffer_max_length, initial_collect_steps,
            collect_steps_per_iteration, fc_layer_params, batch_size, learning_rate, gamma,
            n_step_update, target_update_period, eval_interval, num_eval_episodes, log_interval,
            activation='relu', adam_eps=1e-7, temperature_start=1.0, temperature_end=0.01,
            exploration='boltzmann', epsilon_start=1.0, epsilon_end=0.05, double_dqn=False, loss_fn='mse'):
        if loss_fn not in ('mse', 'huber'):
            raise ValueError('Loss must be mse or huber.')
        if exploration not in ('boltzmann', 'epsilon_greedy'):
            raise ValueError('Exploration must be boltzmann or epsilon_greedy.')
        if exploration == 'boltzmann' and min(temperature_start, temperature_end) <= 0:
            raise ValueError('Exploration temperatures must be positive.')
        if exploration == 'epsilon_greedy' and not 0 <= epsilon_end <= epsilon_start <= 1:
            raise ValueError('Epsilon must decrease within [0, 1].')
        if n_step_update < 1 or target_update_period < 1:
            raise ValueError('n_step_update and target_update_period must be positive.')
        step = train_env.reset()
        observation_size = step.observation.shape[-1]
        no_actions = int(train_env.action_spec().maximum) + 1 # nombres d'actions maximum pour tous les états
        network = QNetwork(observation_size, no_actions, fc_layer_params, activation)
        target = deepcopy(network).eval()
        optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate, eps=adam_eps)
        no_drivers = 1 if step.observation.ndim == 1 else step.observation.shape[0]
        replay = ReplayBuffer(replay_buffer_max_length * no_drivers, observation_size)
        pending = [deque() for _ in range(no_drivers)] # garder temporairement les transitions en attente, le temps d’avoir assez de pas pour construire les expériences à n_step_update pas

        def collect(random_actions=False, **exploration_options): # collecte des transitions pour le replay buffer
            nonlocal step
            if np.any(step.is_last()):
                step = train_env.reset()
            observations = np.atleast_2d(step.observation)
            actions = (np.random.randint(no_actions, size=no_drivers) if random_actions
                    else self.choose_actions(network, observations, **exploration_options))
            following = train_env.step(int(actions[0]) if no_drivers == 1 else actions)
            next_observations = np.atleast_2d(following.observation)
            rewards = np.atleast_1d(following.reward)
            discounts = np.atleast_1d(following.discount)
            for i, queue in enumerate(pending):
                queue.append((observations[i].copy(), actions[i], rewards[i], discounts[i],
                            next_observations[i].copy()))
                terminal = bool(np.any(following.is_last()))
                while len(queue) >= n_step_update or (terminal and queue):
                    reward, discount = 0.0, 1.0
                    transitions = list(queue)[:n_step_update]
                    for item in transitions:
                        reward += discount * item[2]
                        discount *= gamma * item[3]
                    replay.add(queue[0][0], queue[0][1], reward, discount, transitions[-1][4])
                    queue.popleft()
            step = following

        for _ in range(max(initial_collect_steps, n_step_update)):
            collect(random_actions=True)
        eval_steps = [0]
        eval_returns = [self.compute_average_return(eval_env, network, num_eval_episodes)]
        losses = []
        print('INFO: Initial average return: %.3f' % eval_returns[0])
        for iteration in range(1, num_iterations + 1):
            if exploration == 'boltzmann':
                temperature = temperature_start + (temperature_end - temperature_start) * (iteration - 1) / num_iterations
                exploration_options = {'temperature': temperature}
            else:
                progress = (iteration - 1) / max(num_iterations - 1, 1)
                epsilon = (1 - progress) * epsilon_start + progress * epsilon_end
                exploration_options = {'epsilon': epsilon}
            for _ in range(collect_steps_per_iteration):
                collect(**exploration_options)
            loss = self.update_network(network, target, optimizer, replay, batch_size,
                                       double_dqn=double_dqn, loss_fn=loss_fn)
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
