"""Classifier, attribute predictor and the per-example sparsity gates.

Every gate maps (normalized) image embeddings to (z, penalty), where z in [0, 1] has one value per concept.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import bernoulli_kl, bin_concrete_sample


class LinearClassifier(nn.Module):
    """Linear layer from (masked) concept scores to classes."""

    def __init__(self, num_concepts, num_classes):
        super().__init__()
        self.W = nn.Parameter(torch.empty(num_concepts, num_classes))
        self.bias = nn.Parameter(torch.zeros(num_classes))
        nn.init.xavier_uniform_(self.W)

    def forward(self, scores, mask=None):
        if mask is not None:
            scores = scores * mask
        return F.linear(scores, self.W.T, self.bias)


class Predictor(nn.Module):
    """Attribute predictor: image embedding -> concept probabilities."""

    def __init__(self, feat_dim, num_concepts):
        super().__init__()
        self.W = nn.Parameter(torch.empty(feat_dim, num_concepts))
        self.bias = nn.Parameter(torch.zeros(num_concepts))
        nn.init.xavier_normal_(self.W)

    def forward(self, features):
        return torch.sigmoid(F.linear(features, self.W.T, self.bias)), self.W.pow(2).sum()


class PerExampleL1(nn.Module):
    """Amortized sigmoid gates with an L1 penalty (summed over the batch)."""

    def __init__(self, feat_dim, num_concepts):
        super().__init__()
        self.encoder = nn.Linear(feat_dim, num_concepts)
        nn.init.xavier_normal_(self.encoder.weight)

    def forward(self, features):
        z = torch.sigmoid(self.encoder(features))
        return z, z.sum()


class PerExampleL0(nn.Module):
    """Amortized Hard Concrete gates (Louizos et al., 2018); penalty summed over the batch."""

    def __init__(self, feat_dim, num_concepts, gamma=-0.1, zeta=1.1, beta=2. / 3.):
        super().__init__()
        self.register_buffer('gamma', torch.tensor(gamma))
        self.register_buffer('zeta', torch.tensor(zeta))
        self.register_buffer('temperature', torch.tensor(beta))
        self.encoder = nn.Linear(feat_dim, num_concepts)
        nn.init.xavier_normal_(self.encoder.weight)

    def forward(self, features):
        loga = self.encoder(features)
        if self.training:
            s = bin_concrete_sample(loga, self.temperature, eps=1e-6)
        else:
            s = torch.sigmoid(loga)
        # stretch to (gamma, zeta) and clamp to [0, 1]
        z = torch.clamp(s * (self.zeta - self.gamma) + self.gamma, 0., 1.)

        # expected L0 norm: P(z > 0) = sigmoid(log_alpha - beta * log(-gamma / zeta))
        p_active = torch.sigmoid(loga - self.temperature * torch.log(-self.gamma / self.zeta))
        return z, p_active.sum()


class BernoulliFixedPrior(nn.Module):
    """Amortized Bernoulli gates; KL to a fixed sparse prior (averaged over the batch)."""

    def __init__(self, feat_dim, num_concepts, prior=1e-4, temperature=0.1):
        super().__init__()
        self.encoder = nn.Linear(feat_dim, num_concepts)
        self.register_buffer('temp', torch.tensor(temperature))
        self.register_buffer('temptest', torch.tensor(0.01))  # unused, kept so that older checkpoints load
        self.register_buffer('prior', torch.tensor(prior))
        nn.init.xavier_normal_(self.encoder.weight)

    def forward(self, features):
        logits = self.encoder(features)
        probs = torch.sigmoid(logits)
        z = bin_concrete_sample(logits, self.temp).clamp(1e-6, 1. - 1e-6) if self.training else probs
        return z, bernoulli_kl(probs, self.prior).sum(1).mean()


GATES = {'l1': PerExampleL1, 'l0': PerExampleL0, 'bernoulli': BernoulliFixedPrior}
