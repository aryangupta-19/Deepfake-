from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluate_celebdv1 import roc_auc


_BATCH_NORMS = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
_BATCH_SIZE = 32


def _batch_stats_enabled(bn_mode):
    if isinstance(bn_mode, bool):
        return bn_mode
    if bn_mode == "batch":
        return True
    if bn_mode == "running":
        return False
    raise ValueError("bn_mode must be 'batch', 'running', or a boolean.")


@contextmanager
def _model_bn_mode(model, use_batch_stats):
    modules = list(model.modules())
    module_modes = [(module, module.training) for module in modules]
    batch_norm_modes = [
        (module, module.track_running_stats)
        for module in modules
        if isinstance(module, _BATCH_NORMS)
    ]

    try:
        model.eval()
        for module, _ in batch_norm_modes:
            if not use_batch_stats and (
                module.running_mean is None or module.running_var is None
            ):
                raise RuntimeError(
                    "Running-statistics mode requires BatchNorm running buffers."
                )
            module.track_running_stats = not use_batch_stats
            module.train(use_batch_stats)
        yield
    finally:
        for module, track_running_stats in batch_norm_modes:
            module.track_running_stats = track_running_stats
        for module, training in module_modes:
            module.training = training


def _model_device(model, fallback):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return fallback


def compute_signals(model, anchor, ref, bn_mode):
    """Compare the current model's anchor predictions with a reference."""
    images = anchor["images"]
    labels = anchor["labels"]
    device = _model_device(model, images.device)
    images = images.to(device=device, dtype=torch.float32)
    labels = labels.to(device=device, dtype=torch.long)
    reference_probs = ref["probs"].to(device=device, dtype=torch.float32)
    reference_labels = ref.get("predicted_labels")
    if reference_labels is None:
        reference_labels = reference_probs.argmax(dim=1)
    else:
        reference_labels = reference_labels.to(device=device, dtype=torch.long)

    if images.ndim != 4 or labels.ndim != 1 or len(images) != len(labels):
        raise ValueError("Anchor tensors must have shapes [N,C,H,W] and [N].")
    if reference_probs.shape != (len(images), 2):
        raise ValueError("Reference probabilities must have shape [N,2].")
    if reference_labels.shape != labels.shape:
        raise ValueError("Reference predicted labels must have shape [N].")
    if len(images) == 0:
        raise ValueError("Cannot compute anchor signals for an empty anchor set.")

    logits_batches = []
    with _model_bn_mode(model, _batch_stats_enabled(bn_mode)):
        with torch.no_grad():
            for start in range(0, len(images), _BATCH_SIZE):
                batch = images[start : start + _BATCH_SIZE]
                logits_batches.append(model({"image": batch})["cls"])

    current_logits = torch.cat(logits_batches)
    current_probs = current_logits.softmax(dim=1)
    current_labels = current_probs.argmax(dim=1)
    current_auc = roc_auc(
        labels.detach().cpu().tolist(),
        current_probs[:, 1].detach().cpu().tolist(),
    )
    kl_drift = F.kl_div(
        current_probs.clamp_min(1e-8).log(),
        reference_probs,
        reduction="none",
    ).sum(dim=1).mean()

    return {
        "auc_drop": float(ref["auc"] - current_auc),
        "kl_drift": float(kl_drift.item()),
        "flip_rate": float((current_labels != reference_labels).float().mean().item()),
        "fake_share_shift": float(
            (
                (current_labels == 1).float().mean()
                - (reference_labels == 1).float().mean()
            )
            .abs()
            .item()
        ),
    }


def _mask_test_gradients(adapter, params, gradients):
    if not getattr(adapter, "filter_grad", False):
        return gradients

    bn_parameter_ids = set()
    bn_gradients = []
    for module in adapter.model.modules():
        if isinstance(module, _BATCH_NORMS):
            for param in (module.weight, module.bias):
                if param is not None:
                    bn_parameter_ids.add(id(param))
                    index = next(
                        (i for i, candidate in enumerate(params) if candidate is param),
                        None,
                    )
                    if index is not None and gradients[index] is not None:
                        bn_gradients.append(gradients[index].flatten())

    if not bn_gradients:
        return [
            gradient
            if gradient is None or id(param) in bn_parameter_ids
            else torch.zeros_like(gradient)
            for param, gradient in zip(params, gradients)
        ]

    bn_gradient = torch.cat(bn_gradients)
    masked = []
    for param, gradient in zip(params, gradients):
        if gradient is None or id(param) in bn_parameter_ids:
            masked.append(gradient)
            continue
        padded_size = max(gradient.numel(), bn_gradient.numel())
        padded_gradient = F.pad(gradient.flatten(), (0, padded_size - gradient.numel()))
        padded_bn_gradient = F.pad(
            bn_gradient, (0, padded_size - bn_gradient.numel())
        )
        similarity = F.cosine_similarity(
            padded_gradient.unsqueeze(0),
            padded_bn_gradient.unsqueeze(0),
            dim=1,
        ).item()
        masked.append(
            gradient if similarity > adapter.psi else torch.zeros_like(gradient)
        )
    return masked


@torch.enable_grad()
def grad_cosine(adapter, loss_B, anchor):
    """Cosine between masked test-loss and real-label anchor CE gradients."""
    if not isinstance(loss_B, torch.Tensor) or loss_B.numel() != 1:
        raise ValueError("loss_B must be a scalar tensor with a gradient graph.")

    model = adapter.model
    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        raise ValueError("The adapter model has no trainable parameters.")
    test_gradients = torch.autograd.grad(
        loss_B,
        params,
        retain_graph=True,
        allow_unused=True,
    )
    test_gradients = _mask_test_gradients(adapter, params, test_gradients)

    device = _model_device(model, anchor["images"].device)
    images = anchor["images"].to(device=device, dtype=torch.float32)
    labels = anchor["labels"].to(device=device, dtype=torch.long)
    if len(images) == 0:
        raise ValueError("Cannot compute grad_cosine for an empty anchor set.")
    sample_count = min(_BATCH_SIZE, len(images))
    indices = torch.randperm(len(images), device=device)[:sample_count]
    images = images[indices]
    labels = labels[indices]

    use_batch_stats = bool(getattr(adapter, "use_batch_stats", False))
    with _model_bn_mode(model, use_batch_stats):
        anchor_logits = model({"image": images})["cls"]
        anchor_loss = F.cross_entropy(anchor_logits, labels)
        anchor_gradients = torch.autograd.grad(
            anchor_loss,
            params,
            retain_graph=True,
            allow_unused=True,
        )

    test_vector = torch.cat(
        [
            gradient.detach().flatten()
            if gradient is not None
            else torch.zeros_like(param).flatten()
            for param, gradient in zip(params, test_gradients)
        ]
    )
    anchor_vector = torch.cat(
        [
            gradient.detach().flatten()
            if gradient is not None
            else torch.zeros_like(param).flatten()
            for param, gradient in zip(params, anchor_gradients)
        ]
    )
    return float(
        F.cosine_similarity(
            test_vector.unsqueeze(0),
            anchor_vector.unsqueeze(0),
            dim=1,
        ).item()
    )
