import torch
import yaml
from torch import nn

from adapters import create_adapter


class TinyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(4, 2)

    def forward(self, batch):
        return {"cls": self.classifier(batch["features"])}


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
    predictions = adapter.adapt_and_predict(data)

    assert predictions["cls"].shape == (4, 2)
    assert predictions["prob"].shape == (4,)
    assert torch.isfinite(predictions["cls"]).all()
    assert torch.isfinite(predictions["prob"]).all()

    print(f"Smoke test passed on {device}.")
    print(f"Logits shape: {tuple(predictions['cls'].shape)}")
    print(f"Probability shape: {tuple(predictions['prob'].shape)}")


if __name__ == "__main__":
    main()
