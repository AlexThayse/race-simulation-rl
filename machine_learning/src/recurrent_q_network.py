"""Recurrent Q-network architecture and PyTorch state-dict checkpoints."""

import torch
from torch import nn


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
