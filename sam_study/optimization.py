from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


def global_norm(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(tensor) for tensor in tensors]))


@contextmanager
def frozen_bn_buffers(model: nn.Module):
    """Use batch statistics, but preserve every BN running buffer on the SAM pass."""
    buffers = [(buffer, buffer.clone()) for module in model.modules()
               if isinstance(module, nn.modules.batchnorm._BatchNorm)
               for buffer in (module.running_mean, module.running_var, module.num_batches_tracked)
               if buffer is not None]
    try:
        yield
    finally:
        with torch.no_grad():
            for buffer, original in buffers:
                buffer.copy_(original)


def optimization_step(model: nn.Module, optimizer: torch.optim.Optimizer,
                      inputs: torch.Tensor, targets: torch.Tensor, mode: str,
                      rho: float, generator: torch.Generator) -> dict:
    """A single SGD update; weight decay is applied only by the base optimizer."""
    optimizer.zero_grad(set_to_none=True)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if mode == "sgd":
        logits = model(inputs)
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()
        return {"loss": loss.item(), "correct": int((logits.argmax(1) == targets).sum()),
                "forwards": 1, "backwards": 1, "perturbation_norm": 0.0}

    if mode not in {"sam", "rp"}:
        raise ValueError(mode)
    if mode == "sam":
        logits = model(inputs)
        clean_loss = F.cross_entropy(logits, targets)
        clean_loss.backward()
        directions = [p.grad.detach() if p.grad is not None else torch.zeros_like(p)
                      for p in parameters]
    else:
        directions = [torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=generator)
                      for p in parameters]

    norm = global_norm(directions)
    if not torch.isfinite(norm):
        raise FloatingPointError("Non-finite perturbation direction")
    perturbations = [direction * (rho / norm.clamp_min(1e-12)) for direction in directions]
    del directions
    originals = [p.detach().clone() for p in parameters]
    optimizer.zero_grad(set_to_none=True)
    try:
        with torch.no_grad():
            for parameter, delta in zip(parameters, perturbations):
                parameter.add_(delta)
        if mode == "sam":
            with frozen_bn_buffers(model):
                perturbed_logits = model(inputs)
                perturbed_loss = F.cross_entropy(perturbed_logits, targets)
                perturbed_loss.backward()
        else:
            # RP needs one forward/backward. Its BN buffers update on this pass.
            perturbed_logits = model(inputs)
            perturbed_loss = F.cross_entropy(perturbed_logits, targets)
            perturbed_loss.backward()
    finally:
        # copy_ avoids roundoff drift from add_(delta); sub_(delta).
        with torch.no_grad():
            for parameter, original in zip(parameters, originals):
                parameter.copy_(original)
    optimizer.step()
    logged_logits = logits if mode == "sam" else perturbed_logits
    logged_loss = clean_loss if mode == "sam" else perturbed_loss
    return {"loss": logged_loss.item(), "correct": int((logged_logits.argmax(1) == targets).sum()),
            "forwards": 2 if mode == "sam" else 1, "backwards": 2 if mode == "sam" else 1,
            "perturbation_norm": global_norm(perturbations).item()}
