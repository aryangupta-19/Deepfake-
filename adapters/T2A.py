from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from adapters.base_adapter import BaseAdapter
from losses import compute_noise_tolerant_negative_loss


class T2AAdapter(BaseAdapter):
    def setup_adapter(self):
        self.steps = self.config.get("steps")
        if self.config.get("episodic", False):
            raise ValueError("T2A resets are only supported between datasets.")
        if self.config.get("entropy_fn") != "entropy":
            raise NotImplementedError(
                f"Entropy function {self.config.get('entropy_fn')} not implemented"
            )
        self.e_margin = self.config["e_margin"]
        self.entropy_weighting = self.config["entropy_weighting"]
        self.filter_grad = self.config["filter_grad"]
        self.noise_type = self.config.get("noise_type")
        self.gamma = self.config.get("gamma")
        self.l1_lambda = self.config.get("l1_lambda")
        self.psi = self.config.get("psi")
        self.alpha = self.config.get("alpha")
        self.beta = self.config.get("beta")
        self.use_batch_stats = self.config["use_batch_stats"]

    def setup_model(self):
        """Configure model for adaptation"""
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = self.setup_optimizer(params)
        self.model_state = deepcopy(self.model.state_dict())
        self.optimizer_state = deepcopy(self.optimizer.state_dict())
        self.configure_batch_norm()

    def configure_batch_norm(self):
        self.model.eval()
        if self.use_batch_stats:
            for module in self.model.modules():
                if isinstance(
                    module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
                ):
                    module.track_running_stats = False
                    module.train()

    def reset(self):
        """Restore the initial state between independent dataset streams."""
        if self.model_state is None or self.optimizer_state is None:
            raise RuntimeError("Cannot reset without saved model/optimizer state")
        self.model.load_state_dict(self.model_state)
        self.optimizer.load_state_dict(self.optimizer_state)
        self.configure_batch_norm()

    @torch.enable_grad()
    def entropy_minimization(self, logits):
        probs = logits.softmax(dim=1)
        entropy = -(probs * logits.log_softmax(dim=1)).sum(dim=1)
        if self.entropy_weighting:
            entropy = entropy * torch.exp(-(entropy - self.e_margin))
        return entropy.mean()

    @torch.enable_grad()
    def noise_tolerant_negative_loss(self, logits):
        loss = compute_noise_tolerant_negative_loss(
            logits,
            noise_type=self.noise_type,
            gamma=self.gamma,
            alpha=self.alpha,
            beta=self.beta,
        )
        return loss

    def perform_gradient_masking(self):
        bn_parameter_ids = set()
        bn_grads = []
        for module in self.model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                for param in (module.weight, module.bias):
                    if param is not None:
                        bn_parameter_ids.add(id(param))
                        if param.grad is not None:
                            bn_grads.append(param.grad.flatten())

        if not bn_grads:
            for param in self.model.parameters():
                if param.grad is not None and id(param) not in bn_parameter_ids:
                    param.grad.zero_()
            return

        bn_grad_vector = torch.cat(bn_grads)
        for param in self.model.parameters():
            if param.grad is None or id(param) in bn_parameter_ids:
                continue
            param_grad = param.grad.flatten()
            padded_size = max(param_grad.numel(), bn_grad_vector.numel())
            padded_param_grad = F.pad(
                param_grad, (0, padded_size - param_grad.numel())
            )
            padded_bn_grad = F.pad(
                bn_grad_vector, (0, padded_size - bn_grad_vector.numel())
            )
            similarity = F.cosine_similarity(
                padded_param_grad.unsqueeze(0),
                padded_bn_grad.unsqueeze(0),
                dim=1,
            ).item()
            if similarity <= self.psi:
                param.grad.zero_()

    @torch.enable_grad()
    def forward(self, data_dict: dict) -> dict:
        for _ in range(self.steps):
            logits = self.model(data_dict)["cls"]
            loss = self.noise_tolerant_negative_loss(
                logits
            ) + self.entropy_minimization(logits)
            if self.l1_lambda:
                l1_penalty = sum(
                    torch.norm(param, p=1)
                    for param in self.model.parameters()
                    if param.requires_grad
                )
                loss = loss + self.l1_lambda * l1_penalty
            self.optimizer.zero_grad()
            loss.backward()
            if self.filter_grad:
                self.perform_gradient_masking()
            self.optimizer.step()

        with torch.no_grad():
            logits = self.model(data_dict)["cls"]
            prob = logits.softmax(1)[:, 1]

        return {"cls": logits, "prob": prob}
