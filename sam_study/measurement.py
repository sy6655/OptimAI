from __future__ import annotations

import math
from dataclasses import asdict
from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .config import Config, MeasurementConfig
from .optimization import global_norm
from .utils import fingerprint, preserve_rng, source_fingerprint


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    was_training = model.training
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    try:
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            total_loss += F.cross_entropy(logits, targets, reduction="sum").item()
            correct += int((logits.argmax(1) == targets).sum())
            count += targets.numel()
    finally:
        model.train(was_training)
    if not count:
        raise ValueError("Evaluation loader is empty")
    return {"loss": total_loss / count, "accuracy": 100.0 * correct / count, "count": count}


def mean_loss_gradient(model: nn.Module, loader: DataLoader, device: torch.device,
                       parameters: list[torch.Tensor]) -> tuple[float, list[torch.Tensor]]:
    """Differentiate the *entire fixed subset* at one shared parameter vector."""
    count = len(loader.dataset)
    accumulated = [torch.zeros_like(parameter) for parameter in parameters]
    total_loss = 0.0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        loss = F.cross_entropy(model(inputs), targets, reduction="sum") / count
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        total_loss += loss.item()
        for destination, gradient in zip(accumulated, gradients):
            if gradient is not None:
                destination.add_(gradient.detach())
    return total_loss, accumulated


def neighborhood_sharpness(model: nn.Module, loader: DataLoader, device: torch.device,
                           config: MeasurementConfig, normalized: bool = False) -> dict:
    """PGA in u coordinates: delta=u, or delta=max(abs(w), floor)*u.

    The returned maximum is a lower-bound estimate, not an exact maximization.
    BatchNorm must be in evaluation mode before calling this function.
    """
    parameters = [p for p in model.parameters() if p.requires_grad]
    originals = [p.detach().clone() for p in parameters]
    scales = [p.abs().clamp_min(config.scale_floor) for p in originals] if normalized else None
    radius = config.normalized_rho if normalized else config.rho
    step_size = config.normalized_step_size if normalized else config.step_size
    step_size = step_size if step_size is not None else 2 * radius / config.steps
    generator = torch.Generator(device=device).manual_seed(config.probe_seed)
    baseline = evaluate(model, loader, device)["loss"]
    best_loss, best_norm = baseline, 0.0
    restart_values = []
    try:
        for restart in range(config.restarts):
            if restart == 0:
                coordinates = [torch.zeros_like(p) for p in parameters]
            else:
                coordinates = [torch.randn(p.shape, device=p.device, dtype=p.dtype, generator=generator)
                               for p in parameters]
                norm = global_norm(coordinates).clamp_min(1e-12)
                coordinates = [u * (radius / norm) for u in coordinates]
            restart_best = baseline
            for step in range(config.steps + 1):
                with torch.no_grad():
                    for index, (parameter, original, u) in enumerate(zip(parameters, originals, coordinates)):
                        parameter.copy_(original + (scales[index] * u if scales is not None else u))
                if step == config.steps:
                    loss = evaluate(model, loader, device)["loss"]
                    gradients = None
                else:
                    loss, gradients = mean_loss_gradient(model, loader, device, parameters)
                if not math.isfinite(loss):
                    raise FloatingPointError("Non-finite sharpness loss")
                restart_best = max(restart_best, loss)
                if loss > best_loss:
                    best_loss, best_norm = loss, global_norm(coordinates).item()
                if gradients is None:
                    break
                if scales is not None:
                    for gradient, scale in zip(gradients, scales):
                        gradient.mul_(scale)
                norm = global_norm(gradients)
                if not torch.isfinite(norm):
                    raise FloatingPointError("Non-finite sharpness gradient")
                if norm.item() < 1e-12:
                    break
                for u, gradient in zip(coordinates, gradients):
                    u.add_(gradient * (step_size / norm))
                projection = (radius / global_norm(coordinates).clamp_min(1e-12)).clamp(max=1.0)
                for u in coordinates:
                    u.mul_(projection)
            restart_values.append(max(0.0, restart_best - baseline))
    finally:
        with torch.no_grad():
            for parameter, original in zip(parameters, originals):
                parameter.copy_(original)
    return {"value": max(0.0, best_loss - baseline), "base_loss": baseline,
            "max_loss": best_loss, "coordinate_norm": best_norm, "rho": radius,
            "restart_values": restart_values}


def hessian_vector_product(model: nn.Module, loader: DataLoader, device: torch.device,
                           parameters: list[torch.Tensor], vector: list[torch.Tensor]) -> list[torch.Tensor]:
    result = [torch.zeros_like(p) for p in parameters]
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        loss = F.cross_entropy(model(inputs), targets, reduction="sum") / len(loader.dataset)
        gradients = torch.autograd.grad(loss, parameters, create_graph=True, allow_unused=True)
        terms = [(gradient * direction).sum() for gradient, direction in zip(gradients, vector)
                 if gradient is not None and gradient.requires_grad]
        if not terms:
            continue
        products = torch.autograd.grad(sum(terms), parameters, allow_unused=True)
        for destination, product in zip(result, products):
            if product is not None:
                destination.add_(product.detach())
    return result


def dot(left: list[torch.Tensor], right: list[torch.Tensor]) -> torch.Tensor:
    return sum((a * b).sum() for a, b in zip(left, right))


def lanczos_largest(hvp: Callable, parameters: list[torch.Tensor], steps: int,
                    seed: int, tolerance: float) -> dict:
    """Estimate the largest algebraic eigenvalue, including indefinite Hessians.

    Three-term Lanczos keeps only two parameter-sized vectors, with a small
    tridiagonal Ritz problem. The residual is reported; no convergence is assumed.
    """
    generator = torch.Generator(device=parameters[0].device).manual_seed(seed)
    vector = [torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=generator) for p in parameters]
    norm = global_norm(vector)
    vector = [value / norm for value in vector]
    previous = [torch.zeros_like(p) for p in parameters]
    previous_beta = 0.0
    alphas, betas = [], []
    value, residual = 0.0, math.inf
    for iteration in range(steps):
        product = hvp(vector)
        alpha = dot(vector, product).item()
        remainder = [p - alpha * v - previous_beta * old for p, v, old in zip(product, vector, previous)]
        # One extra local orthogonalization limits roundoff without storing a basis.
        correction = dot(vector, remainder)
        remainder = [r - correction * v for r, v in zip(remainder, vector)]
        beta = global_norm(remainder).item()
        if not math.isfinite(alpha) or not math.isfinite(beta):
            raise FloatingPointError("Non-finite Hessian-vector product")
        alphas.append(alpha)
        matrix = torch.diag(torch.tensor(alphas, dtype=torch.float64))
        if betas:
            off_diagonal = torch.tensor(betas, dtype=torch.float64)
            matrix += torch.diag(off_diagonal, 1) + torch.diag(off_diagonal, -1)
        eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
        value = eigenvalues[-1].item()
        residual = abs(beta * eigenvectors[-1, -1].item())
        if beta < 1e-10 or (iteration >= 2 and residual <= tolerance * max(1.0, abs(value))):
            break
        previous, vector = vector, [r / beta for r in remainder]
        previous_beta = beta
        betas.append(beta)
    return {"lambda_max": value, "residual": residual, "iterations": len(alphas),
            "converged": residual <= tolerance * max(1.0, abs(value)), "estimator": "lanczos"}


def measurement_protocol(config: Config, data_metadata: dict) -> dict:
    return {"version": 1, "dataset": config.dataset, "model": config.model,
            "measurement_source_sha256": source_fingerprint(),
            "data": data_metadata, "measurement": asdict(config.measurement),
            "bn_mode": "eval-frozen-running-buffers", "loss": "mean-cross-entropy-no-weight-decay",
            "parameters": "all-trainable-including-bn-and-bias",
            "normalized_constraint": "delta=max(abs(w),scale_floor)*u; global-l2(u)<=normalized_rho",
            "train_loss_for_matching": "full-clean-training-set"}


def measure_model(model: nn.Module, loader: DataLoader, device: torch.device,
                  config: Config, data_metadata: dict, include_hessian: bool = True) -> dict:
    modes = [(module, module.training) for module in model.modules()]
    protocol = measurement_protocol(config, data_metadata)
    with preserve_rng():
        model.eval()
        try:
            ordinary = neighborhood_sharpness(model, loader, device, config.measurement)
            normalized = neighborhood_sharpness(model, loader, device, config.measurement, normalized=True)
            result = {"sharpness": ordinary["value"], "normalized_sharpness": normalized["value"],
                      "probe_loss": ordinary["base_loss"], "ordinary_details": ordinary,
                      "normalized_details": normalized, "protocol": protocol,
                      "protocol_sha256": fingerprint(protocol)}
            if include_hessian and config.measurement.hessian_steps:
                parameters = [p for p in model.parameters() if p.requires_grad]
                hessian = lanczos_largest(
                    lambda vector: hessian_vector_product(model, loader, device, parameters, vector),
                    parameters, config.measurement.hessian_steps, config.measurement.probe_seed + 1,
                    config.measurement.hessian_tolerance,
                )
                result.update(hessian_lambda_max=hessian["lambda_max"], hessian_details=hessian)
            return result
        finally:
            for module, training in modes:
                module.training = training
