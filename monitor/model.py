"""The M1 network. Apart from probe.py, so that importing that needs no torch."""
import torch
from torch import nn


class Probe(nn.Module):
    """Standardize and project the features (fitted once), a small MLP, then a moving average of its logits."""

    SMOOTHING = 2 / (10 + 1)  # an exponential average over about 10 steps

    def __init__(self, dim=4096, components=64, hidden=64):
        super().__init__()
        self.project = nn.Linear(dim, components).requires_grad_(False)
        self.mlp = nn.Sequential(nn.Linear(components, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, state=None):
        """(B, T, dim) -> smoothed logits (B, T) and the state to continue from."""
        logits, smoothed = self.mlp(self.project(x)).squeeze(-1), []
        for logit in logits.unbind(1):
            state = logit if state is None else state + self.SMOOTHING * (logit - state)
            smoothed.append(state)
        return torch.stack(smoothed, 1), state


def load_model(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    weights = torch.load(path, map_location=device, weights_only=True)
    components, dim = weights["project.weight"].shape
    model = Probe(dim, components, len(weights["mlp.0.weight"])).to(device)
    model.load_state_dict(weights)
    return model.eval()
