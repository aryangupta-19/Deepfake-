import torch
import torch.nn as nn
from torch.nn import functional as F


class Entropy(nn.Module):
    def __init__(self):
        super(Entropy, self).__init__()

    def __call__(self, logits):
        return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)


class NormalizedLoss(torch.nn.Module):
    def __init__(self, num_classes: int = 2, gamma: float = 0.0):
        super(NormalizedLoss, self).__init__()
        self.gamma = gamma
        self.num_classes = num_classes

    def forward(self, input, target):
        target = target.view(-1, 1)
        logpt = F.log_softmax(input, dim=1)
        norm = torch.sum(-1 * (1 - logpt.data.exp()) ** self.gamma * logpt, dim=1)
        logpt = logpt.gather(1, target)
        logpt = logpt.view(-1)
        pt = torch.autograd.Variable(logpt.data.exp())
        loss = -1 * (1 - pt) ** self.gamma * logpt
        loss = loss / norm

        return loss.mean()


class NormalizedNegativeLoss(torch.nn.Module):
    def __init__(self, num_classes: int = 2, gamma: float = 0.0) -> None:
        super().__init__()
        self.gamma = gamma
        self.num_classes = num_classes

    def forward(self, input, target):
        p0 = input.softmax(dim=1).min().detach().clamp(min=1e-8, max=1 - 1e-4)
        logmp = p0.log()
        constant = -((1 - p0) ** self.gamma) * logmp
        target = target.view(-1, 1)
        logpt = F.log_softmax(input, dim=1).clamp(min=logmp)
        norm = torch.sum(-1 * (1 - logpt.data.exp()) ** self.gamma * logpt, dim=1)
        logpt = logpt.gather(1, target)
        logpt = logpt.view(-1)
        pt = torch.autograd.Variable(logpt.data.exp())
        loss = -1 * (1 - pt) ** self.gamma * logpt
        denominator = (self.num_classes * constant - norm).clamp_min(
            torch.finfo(input.dtype).eps
        )
        loss = 1 - (constant - loss) / denominator
        return loss.mean()


def noisy_pseudo_labels(probs, noise_type: str = "bernoulli"):
    if noise_type != "bernoulli":
        raise NotImplementedError(
            f"Noisy pseudo-label type {noise_type} is not implemented"
        )

    with torch.no_grad():
        pseudo_labels = probs.argmax(dim=-1)
        predicted_prob = probs.gather(1, pseudo_labels.unsqueeze(1)).squeeze(1)
        flip = torch.bernoulli((1 - predicted_prob).clamp(0, 1)).bool()
        return torch.where(flip, 1 - pseudo_labels, pseudo_labels)


def compute_noise_tolerant_negative_loss(
    x,
    noise_type: str = "bernoulli",
    gamma: float = 2.0,
    alpha: float = 1.0,
    beta: float = 1.0,
):  # -> torch.Tensor:
    num_classes = x.shape[1]
    probs = x.softmax(-1)  # shape: (batch_size, num_classes)
    flipped_labels = noisy_pseudo_labels(probs, noise_type=noise_type)
    # Eq. 10 in the paper
    Lnorm = NormalizedLoss(num_classes=num_classes, gamma=gamma)(x, flipped_labels)
    # Eq. 11 in the paper
    Lnn = NormalizedNegativeLoss(
        num_classes=num_classes, gamma=gamma
    )(x, flipped_labels)
    return alpha * Lnorm + beta * Lnn  # Eq. 12 in the paper
