"""Inference-only extracts from the hash-pinned ERA baseline archive.

See each section for the source member. Removed training and mutable memory
methods; renamed the two encoder classes to avoid the old import-name conflict.
The cluster selector also returns its intermediate values for the trace.
The reference test executes the original, unmodified class code.
"""
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn



# archive: project/src/era_framework/agents/encoder.py
class ERAEncoder(nn.Module):
    def __init__(self, input_dim=13, latent_dim=128):
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim)
        )
        self.rho = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim)
        )

    def forward(self, event_list):
        # Check if we are processing a Batch (3D) or Single Item (2D)
        is_batched = event_list.dim() == 3

        x = self.phi(event_list)

        if is_batched:
            # Batched processing: x is (Batch, N, 256)
            weights = 1.0 / (torch.norm(x, dim=2, keepdim=True) + 1e-6)
            # Sum across the sequence length (dim=1) for permutation invariance
            x = torch.sum(x * weights, dim=1)
        else:
            # Single item processing: x is (N, 256)
            weights = 1.0 / (torch.norm(x, dim=1, keepdim=True) + 1e-6)
            x = torch.sum(x * weights, dim=0, keepdim=True)

        z_t = self.rho(x)
        return z_t


# archive: project/src/era_framework/agents/stabilizer.py
class LyapunovStabilizer(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.P = nn.Parameter(torch.eye(latent_dim), requires_grad=False)

    def get_energy(self, z):
        return torch.mm(torch.mm(z, self.P), z.t())

    def is_stable(self, z_current, z_next_pred_batch):
        v_curr = self.get_energy(z_current)

        # Efficient batched energy calculation
        P_z_next = torch.mm(z_next_pred_batch, self.P)
        v_next_batch = torch.sum(P_z_next * z_next_pred_batch, dim=1).view(-1, 1)

        stable_mask = (v_next_batch < v_curr).squeeze(1)

        return stable_mask

    def is_stable_batch(self, z_current, z_next_pred_batch):
        return self.is_stable(z_current, z_next_pred_batch)


# archive: project/src/era_framework/agents/agent.py
def clustered_bayesian_selection(
    valid_actions, valid_weights, sim_threshold=0.8
):
    # The caller handles empty and singleton sets before clustering.

    # 1. Normalize actions to get directional vectors
    dirs = valid_actions / (valid_actions.norm(dim=1, keepdim=True) + 1e-6)

    # O(1) step pairwise cosine similarity matrix
    sim_matrix = dirs @ dirs.t()
    # Adjacency matrix for cluster membership
    adjacency = sim_matrix > sim_threshold
    # Compute cluster weights (sum of weights per row cluster)
    cluster_weights = adjacency.float() @ valid_weights
    # Select best cluster index
    best_idx = torch.argmax(cluster_weights)
    win_mask = adjacency[best_idx]

    win_actions = valid_actions[win_mask]
    win_weights = valid_weights[win_mask]

    win_weights = win_weights / (win_weights.sum() + 1e-6)
    final_action = (win_weights.unsqueeze(1) * win_actions).sum(dim=0)

    return final_action, adjacency, cluster_weights, int(best_idx)


# archive: project/src/config.py
@dataclass
class ModelConfig:
    input_dim: int = 13
    latent_dim: int = 128
    hidden_dim: int = 256
    action_dim: int = 3
    use_inverse_norm_weights: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


# archive: project/src/encoder.py
class BCEventEncoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.phi = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.latent_dim),
        )
        self.rho = nn.Sequential(
            nn.Linear(config.latent_dim, config.latent_dim),
            nn.ReLU(),
            nn.Linear(config.latent_dim, config.latent_dim),
        )

    def forward(
        self,
        event_list: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        single = event_list.dim() == 2
        if single:
            event_list = event_list.unsqueeze(0)
            if mask is not None:
                mask = mask.unsqueeze(0)

        if event_list.dim() != 3:
            raise ValueError(f"Expected 2D or 3D tensor, got {tuple(event_list.shape)}")

        batch_size = event_list.shape[0]
        if event_list.shape[1] == 0:
            zeros = torch.zeros(
                batch_size,
                self.config.latent_dim,
                dtype=event_list.dtype,
                device=event_list.device,
            )
            return zeros.squeeze(0) if single else zeros

        x = self.phi(event_list)

        if mask is None:
            mask = torch.ones(
                event_list.shape[:2], dtype=torch.bool, device=event_list.device
            )
        weights = mask.unsqueeze(-1).float()

        if self.config.use_inverse_norm_weights:
            weights = weights / (torch.norm(x, dim=-1, keepdim=True) + 1e-6)

        pooled = torch.sum(x * weights, dim=1)
        denom = torch.sum(weights, dim=1).clamp_min(1e-6)
        pooled = pooled / denom
        latent = self.rho(pooled)
        return latent.squeeze(0) if single else latent


# archive: project/src/methods/bc/core.py
class BehavioralCloningPolicy(nn.Module):
    def __init__(self, model_config: ModelConfig | None = None, device: str = "cpu"):
        super().__init__()
        self.model_config = model_config or ModelConfig()
        self.device = torch.device(device)
        self.encoder = BCEventEncoder(self.model_config)
        self.head = nn.Sequential(
            nn.Linear(self.model_config.latent_dim, self.model_config.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.model_config.hidden_dim, self.model_config.action_dim),
        )
        self.to(self.device)

    def forward(self, events: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        latent = self.encoder(events, mask=mask)
        return self.head(latent)

    @torch.no_grad()
    def predict(self, event_list: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        event_list = event_list.to(self.device)
        mask = None if mask is None else mask.to(self.device)
        action = self.forward(event_list, mask=mask)
        return action.view(-1) if action.dim() > 1 else action
