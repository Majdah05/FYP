"""Shared-direction, two-query ZO primitives used by clients and the baseline."""
from __future__ import annotations

import hashlib
import math
import time

import torch

from .evaluation import evaluate_model


def stream_seed(seed: int, *parts) -> int:
    data = ':'.join(map(str, (seed, *parts))).encode('ascii')
    return int.from_bytes(hashlib.sha256(data).digest()[:8], 'big') % (2**63)


def shared_direction(model, seed: int, round_id: int):
    """Generate identical signs in a fixed CPU RNG stream on CPU and CUDA."""
    generator = torch.Generator(device='cpu').manual_seed(stream_seed(seed, 'direction', round_id))
    result = []
    for parameter in model.parameters():
        if parameter.requires_grad:
            if not parameter.is_floating_point():
                raise ValueError('ZO requires real floating-point trainable parameters.')
            signs = torch.randint(0, 2, parameter.shape, generator=generator, dtype=torch.int8)
            result.append(signs.to(device=parameter.device, dtype=parameter.dtype).mul_(2).sub_(1))
    if not result:
        raise ValueError('ZO requires at least one trainable parameter.')
    return result


@torch.no_grad()
def loss_difference(model, inputs, targets, direction, mu: float):
    """Return L(w+mu*phi)-L(w-mu*phi), restoring weights even on failure.

    Evaluation mode freezes dropout and model buffers so every replica retains
    the same state. There is no backward graph or local optimizer step.
    """
    parameters = [p for p in model.parameters() if p.requires_grad]
    if len(parameters) != len(direction) or any(p.shape != z.shape for p, z in zip(parameters, direction)):
        raise ValueError('ZO direction does not match trainable parameters.')
    if not math.isfinite(mu) or mu <= 0:
        raise ValueError('ZO perturbation must be finite and positive.')
    originals = [p.detach().clone() for p in parameters]
    buffers = [(b, b.detach().clone()) for b in model.buffers()]
    modes = [(module, module.training) for module in model.modules()]
    criterion = torch.nn.CrossEntropyLoss()
    values = []
    try:
        model.eval()
        for sign in (1, -1):
            for parameter, original, z in zip(parameters, originals, direction):
                parameter.copy_(original + sign * mu * z)
            for buffer, original in buffers:
                buffer.copy_(original)
            value = float(criterion(model(inputs), targets.view(-1).long()).item())
            if not math.isfinite(value):
                raise FloatingPointError('Nonfinite ZO loss; reduce zo_mu or lr.')
            values.append(value)
    finally:
        for parameter, original in zip(parameters, originals):
            parameter.copy_(original)
        for buffer, original in buffers:
            buffer.copy_(original)
        for module, training in modes:
            module.training = training
    return values[0] - values[1]


@torch.no_grad()
def apply_scalar_update(model, direction, scalar: float, lr: float):
    if not math.isfinite(scalar) or not math.isfinite(lr) or lr <= 0:
        raise FloatingPointError('ZO update requires a finite scalar and positive finite lr.')
    parameters = [p for p in model.parameters() if p.requires_grad]
    if len(parameters) != len(direction):
        raise ValueError('ZO direction does not match model.')
    for parameter, z in zip(parameters, direction):
        parameter.add_(z, alpha=-lr * scalar)
        if not torch.isfinite(parameter).all():
            raise FloatingPointError('Nonfinite ZO model; reduce lr or zo_mu.')


def next_batch(loader, iterator):
    try:
        batch = next(iterator)
    except StopIteration:
        iterator = iter(loader)
        try:
            batch = next(iterator)
        except StopIteration as exc:
            raise ValueError('ZO requires a nonempty training loader.') from exc
    return batch, iterator


def step_settings(config, round_id):
    return (config.lr * round_id ** (-config.zo_lr_decay),
            config.zo_mu * round_id ** (-config.zo_mu_decay))


def train_centralized_zo(model, train_loader, val_loader, config, device):
    """Match the scheduled number of client minibatch queries per round.

    The reference has no communication, quantization, or simulated packet loss.
    It makes one synchronized gradient-descent update per round, not full-data
    epochs. Its minibatches come from the centralized training loader.
    """
    model = model.to(device)
    iterator = iter(train_loader)
    batches = max(1, int(round(config.client_fraction * config.num_clients)))
    scale = config.num_clients if config.zo_weighting == 'uniform_sum' else 1
    history = []
    start = time.perf_counter()
    for round_id in range(1, config.rounds + 1):
        lr, mu = step_settings(config, round_id)
        direction = shared_direction(model, config.seed, round_id)
        differences = []
        for _ in range(batches):
            (inputs, targets), iterator = next_batch(train_loader, iterator)
            differences.append(loss_difference(model, inputs.to(device), targets.to(device), direction, mu))
        scalar = scale * math.fsum(differences) / batches
        apply_scalar_update(model, direction, scalar, lr)
        metrics = evaluate_model(model, val_loader, device=device)
        metrics.update(round=round_id, gradient_method='zo', optimizer='gradient_descent',
                       learning_rate=lr, zo_mu=mu, forward_queries=2*batches,
                       training_budget_basis='scheduled client minibatches per round; no full-data epochs')
        history.append(metrics)
    return {'model': model, 'history': history, 'total_time_seconds': time.perf_counter() - start}
