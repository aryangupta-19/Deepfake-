import csv
import sys
import tempfile
import threading
import types
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from torch import nn

from adapters import create_adapter
from anchor import build_anchor_set, compute_reference, load_anchor
from anchor_signals import compute_signals, grad_cosine
from losses import compute_noise_tolerant_negative_loss, noisy_pseudo_labels


class TinyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.normalization = nn.BatchNorm1d(4)
        self.classifier = nn.Linear(4, 2)

    def forward(self, batch):
        features = self.normalization(batch["features"])
        return {"cls": self.classifier(features)}


class TinyReferenceDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.normalization = nn.BatchNorm1d(3)
        self.classifier = nn.Linear(3, 2)

    def forward(self, batch):
        features = batch["image"].mean(dim=(2, 3))
        return {"cls": self.classifier(self.normalization(features))}


def check_noisy_label_flip_rate(device):
    probs = torch.tensor([[0.95, 0.05]], device=device).repeat(10000, 1)
    torch.manual_seed(1234)
    labels = noisy_pseudo_labels(probs)
    flip_rate = (labels != 0).float().mean().item()
    assert abs(flip_rate - 0.05) < 0.01, flip_rate


def check_extreme_probability_losses_are_finite(device):
    logits = torch.tensor(
        [[1000.0, -1000.0], [-1000.0, 1000.0]],
        device=device,
        requires_grad=True,
    )
    probs = logits.softmax(dim=1)
    assert torch.equal(
        probs,
        torch.tensor([[1.0, 0.0], [0.0, 1.0]], device=device),
    )
    torch.manual_seed(4321)
    loss = compute_noise_tolerant_negative_loss(
        logits, noise_type="bernoulli", gamma=2.0
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def check_gradient_masking(adapter, device):
    bn = adapter.model.normalization
    classifier = adapter.model.classifier
    bn.weight.grad = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device)
    bn.bias.grad = torch.zeros(4, device=device)
    classifier.weight.grad = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], device=device
    )
    classifier.bias.grad = torch.tensor([0.0, 1.0], device=device)

    adapter.psi = 0.01
    adapter.perform_gradient_masking()
    assert torch.equal(bn.weight.grad, torch.tensor([1.0, 0.0, 0.0, 0.0], device=device))
    assert torch.equal(bn.bias.grad, torch.zeros(4, device=device))
    assert classifier.weight.grad[0, 0].item() == 1.0
    assert torch.count_nonzero(classifier.bias.grad).item() == 0

    adapter.psi = 1.01
    adapter.perform_gradient_masking()
    assert classifier.weight.grad.count_nonzero().item() == 0


def check_anchor_workflow():
    with tempfile.TemporaryDirectory() as temporary_directory:
        root = Path(temporary_directory)
        manifest_path = root / "manifest.csv"
        rows = []
        colors = {
            "real_a": (20, 70, 180),
            "real_b": (45, 100, 210),
            "fake_a": (180, 35, 40),
            "fake_b": (210, 60, 55),
            "test_only": (90, 90, 90),
        }
        for name, color in colors.items():
            video_path = root / f"{name}.avi"
            frame = np.full((32, 32, 3), color, dtype=np.uint8)
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                2,
                (32, 32),
            )
            assert writer.isOpened(), f"Could not create {video_path}"
            writer.write(frame)
            writer.write(np.clip(frame.astype(np.int16) + 10, 0, 255).astype(np.uint8))
            writer.release()
            if name.startswith("real"):
                split, label = ("train" if name.endswith("a") else "val"), "real"
                dataset = "FF++"
            elif name.startswith("fake"):
                split, label = ("train" if name.endswith("a") else "val"), "fake"
                dataset = "FF++"
            else:
                split, label, dataset = "test", "real", "DFDCP"
            rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "video_path": str(video_path),
                    "label": label,
                }
            )

        with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
            writer = csv.DictWriter(
                manifest_file,
                fieldnames=("dataset", "split", "video_path", "label"),
            )
            writer.writeheader()
            writer.writerows(rows)

        def fake_preprocess_face(image):
            array = np.asarray(image.resize((4, 4)), dtype=np.float32) / 255.0
            return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)

        fake_app = types.SimpleNamespace(
            Image=Image,
            INFERENCE_LOCK=threading.Lock(),
            preprocess_face=fake_preprocess_face,
        )
        with patch.dict(sys.modules, {"app": fake_app}):
            first = build_anchor_set(
                manifest_path, n_per_class=2, seed=17, postproc_mix=0.5
            )
            second = build_anchor_set(
                manifest_path, n_per_class=2, seed=17, postproc_mix=0.5
            )
            overlap_manifest = root / "overlap_manifest.csv"
            with overlap_manifest.open(
                "w", newline="", encoding="utf-8"
            ) as manifest_file:
                writer = csv.DictWriter(
                    manifest_file,
                    fieldnames=("dataset", "split", "video_path", "label"),
                )
                writer.writeheader()
                writer.writerows(
                    rows
                    + [
                        {
                            "dataset": "Celeb-DF-v1",
                            "split": "test",
                            "video_path": rows[0]["video_path"],
                            "label": "real",
                        }
                    ]
                )
            try:
                build_anchor_set(
                    overlap_manifest,
                    n_per_class=2,
                    seed=17,
                    postproc_mix=0,
                )
            except ValueError as error:
                assert "overlap a test split" in str(error)
            else:
                raise AssertionError("Anchor/test video overlap was not rejected.")

        assert first["images"].shape == (4, 3, 4, 4)
        assert torch.equal(
            torch.bincount(first["labels"], minlength=2), torch.tensor([2, 2])
        )
        assert torch.equal(first["images"], second["images"])
        assert torch.equal(first["labels"], second["labels"])

        anchor_path = root / "anchor.pt"
        torch.save(first, anchor_path)
        loaded_once = load_anchor(anchor_path, torch.device("cpu"))
        loaded_twice = load_anchor(anchor_path, torch.device("cpu"))
        assert torch.equal(loaded_once["images"], loaded_twice["images"])
        assert torch.equal(loaded_once["labels"], loaded_twice["labels"])

        torch.manual_seed(2026)
        model = TinyReferenceDetector()
        reference_once = compute_reference(model, loaded_once)
        reference_twice = compute_reference(model, loaded_once)
        assert reference_once["auc"] == reference_twice["auc"]
        assert torch.equal(reference_once["logits"], reference_twice["logits"])
        assert torch.equal(reference_once["probs"], reference_twice["probs"])
        assert torch.equal(
            reference_once["predicted_labels"],
            reference_twice["predicted_labels"],
        )
        assert model.normalization.training is False
        assert model.normalization.track_running_stats is True


def check_anchor_signals():
    images = torch.zeros(4, 3, 2, 2)
    images[:, 0] = torch.tensor([0.8, 0.9, 0.1, 0.2]).view(4, 1, 1)
    anchor = {"images": images, "labels": torch.tensor([0, 0, 1, 1])}
    model = TinyReferenceDetector()
    features = images.mean(dim=(2, 3))
    with torch.no_grad():
        model.normalization.running_mean.copy_(features.mean(dim=0))
        model.normalization.running_var.copy_(features.var(dim=0, unbiased=False))
        model.normalization.weight.fill_(1)
        model.normalization.bias.zero_()
        model.classifier.weight.zero_()
        model.classifier.weight[0, 0] = 1
        model.classifier.weight[1, 0] = -1
        model.classifier.bias.zero_()

    reference = compute_reference(model, anchor)
    model.train()
    initial_state = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }
    initial_modes = [module.training for module in model.modules()]
    signals = compute_signals(model, anchor, reference, bn_mode="batch")
    assert abs(signals["auc_drop"]) < 1e-6, signals
    assert signals["kl_drift"] < 1e-6, signals
    assert signals["flip_rate"] == 0, signals
    assert signals["fake_share_shift"] == 0, signals
    assert all(
        torch.equal(initial_state[key], value)
        for key, value in model.state_dict().items()
    )
    assert [module.training for module in model.modules()] == initial_modes
    assert model.normalization.track_running_stats is True

    with torch.no_grad():
        model.classifier.weight.neg_()
        model.classifier.bias.neg_()
    corrupted = compute_signals(model, anchor, reference, bn_mode="batch")
    assert corrupted["auc_drop"] > 0.5, corrupted
    assert corrupted["kl_drift"] > 0.1, corrupted
    assert corrupted["flip_rate"] > 0.5, corrupted

    with open("configs/T2A.yaml") as config_file:
        config = yaml.safe_load(config_file)
    adapter_model = TinyReferenceDetector()
    adapter = create_adapter(
        model=adapter_model,
        adaptation_method=config["adaptation_method"],
        device=torch.device("cpu"),
        **config["adapter_config"],
    )
    test_batch = {"image": torch.rand(4, 3, 2, 2)}
    test_logits = adapter.model(test_batch)["cls"]
    loss_B = adapter.noise_tolerant_negative_loss(
        test_logits
    ) + adapter.entropy_minimization(test_logits)
    for param in adapter.model.parameters():
        param.grad = torch.full_like(param, 0.37)
    initial_grads = [
        param.grad.detach().clone() for param in adapter.model.parameters()
    ]
    with torch.no_grad():
        similarity = grad_cosine(adapter, loss_B, anchor)
    assert torch.isfinite(torch.tensor(similarity))
    assert -1 <= similarity <= 1
    assert all(
        torch.equal(param.grad, initial)
        for param, initial in zip(adapter.model.parameters(), initial_grads)
    )


def main():
    with open("configs/T2A.yaml") as config_file:
        config = yaml.safe_load(config_file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyDetector().to(device)
    adapter = create_adapter(
        model=model,
        adaptation_method=config["adaptation_method"],
        device=device,
        **config["adapter_config"],
    )
    data = {"features": torch.randn(4, 4, device=device)}

    check_noisy_label_flip_rate(device)
    check_extreme_probability_losses_are_finite(device)
    check_gradient_masking(adapter, device)

    batch_norm = model.normalization
    assert batch_norm.training is True
    assert batch_norm.track_running_stats is False

    initial_params = [
        param.detach().clone() for param in adapter.model.parameters()
    ]
    torch.manual_seed(5678)
    predictions = adapter.adapt_and_predict(data)
    assert predictions["cls"].shape == (4, 2)
    assert predictions["prob"].shape == (4,)
    assert torch.isfinite(predictions["cls"]).all()
    assert torch.isfinite(predictions["prob"]).all()

    first_update_params = [
        param.detach().clone() for param in adapter.model.parameters()
    ]
    assert any(
        not torch.equal(initial, updated)
        for initial, updated in zip(initial_params, first_update_params)
    )

    predictions = adapter.adapt_and_predict(data)
    second_update_params = [
        param.detach().clone() for param in adapter.model.parameters()
    ]
    assert torch.isfinite(predictions["cls"]).all()
    assert any(
        not torch.equal(first, second)
        for first, second in zip(first_update_params, second_update_params)
    )

    check_anchor_workflow()
    check_anchor_signals()

    print(f"Smoke test passed on {device}.")
    print(f"Logits shape: {tuple(predictions['cls'].shape)}")
    print(f"Probability shape: {tuple(predictions['prob'].shape)}")
    print(
        "Noisy-label, loss stability, gradient masking, BN, stream, anchor, and "
        "anchor-signal tests passed."
    )


if __name__ == "__main__":
    main()
