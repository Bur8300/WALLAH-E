"""The M1 network. Apart from probe.py, so that importing that needs no torch."""
import torch
from torch import nn


class Probe(nn.Module):
    def __init__(self, dim=4096, hidden=256):
        super().__init__()
        self.lstm = nn.LSTM(dim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, state=None):
        """(B, T, dim) -> logits (B, T) and the state to continue from."""
        h, state = self.lstm(x, state)
        return self.out(h).squeeze(-1), state


def load_model(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    weights = torch.load(path, map_location=device, weights_only=True)
    hidden, dim = weights["lstm.weight_ih_l0"].shape
    model = Probe(dim, hidden // 4).to(device)
    model.load_state_dict(weights)
    return model.eval()
