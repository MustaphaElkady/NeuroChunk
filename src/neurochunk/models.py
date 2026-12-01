from __future__ import annotations

import math
import torch
from torch import nn


class BoundaryALIF(nn.Module):
    """Exact inference architecture reconstructed from Notebook Cell 88."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        hidden = int(cfg["hidden"])
        self.input_current = nn.Linear(1024, hidden)
        self.recurrent = nn.Linear(hidden, hidden, bias=False)
        self.readout = nn.Linear(hidden, 1)
        self.alpha = math.exp(-1 / float(cfg["tau_membrane_lines"]))
        self.rho = math.exp(-1 / float(cfg["tau_adaptation_lines"]))

    def forward(self, lines: torch.Tensor):
        currents = self.input_current(lines)
        voltage = currents.new_zeros(self.cfg["hidden"])
        spikes = torch.zeros_like(voltage)
        adaptation = torch.zeros_like(voltage)
        threshold = float(self.cfg["base_threshold"])
        sequence = []
        for current in currents.unbind(0):
            voltage = self.alpha * voltage + current + self.recurrent(spikes) - spikes * threshold
            adaptation = self.rho * adaptation + spikes
            threshold = float(self.cfg["base_threshold"]) + float(self.cfg["adaptation_gain"]) * adaptation
            margin = voltage - threshold
            hard = (margin >= 0).to(voltage.dtype)
            soft = torch.sigmoid(float(self.cfg["surrogate_slope"]) * margin)
            spikes = hard + (soft - soft.detach())
            sequence.append(spikes)
        activity = torch.stack(sequence)
        logits = self.readout(activity[1:]).squeeze(-1)
        return logits, activity.detach().sum()


class BoundaryGRU(nn.Module):
    """Exact inference architecture reconstructed from Notebook Cell 88."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.gru = nn.GRU(1024, int(hidden_size), batch_first=True)
        self.readout = nn.Linear(int(hidden_size), 1)

    def forward(self, vectors: torch.Tensor):
        states, _ = self.gru(vectors.unsqueeze(0))
        return self.readout(states[0, 1:]).squeeze(-1)
