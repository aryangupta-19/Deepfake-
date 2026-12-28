import torch
import yaml
from torch import nn

from adapters import create_adapter
from losses import compute_noise_tolerant_negative_loss, noisy_pseudo_labels


class TinyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.normalization = nn.BatchNorm1d(4)
        self.classifier = nn.Linear(4, 2)

    def forward(self, batch):
        features = self.normalization(batch["features"])
        return {"cls": self.classifier(features)}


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

    print(f"Smoke test passed on {device}.")
    print(f"Logits shape: {tuple(predictions['cls'].shape)}")
    print(f"Probability shape: {tuple(predictions['prob'].shape)}")
    print("Noisy-label, loss stability, gradient masking, BN, and stream tests passed.")


if __name__ == "__main__":
    main()
