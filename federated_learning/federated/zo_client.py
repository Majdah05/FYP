"""A persistent synchronized model replica that uploads only a scalar message."""
from __future__ import annotations

import time

from federated_learning.training.zo import (
    apply_scalar_update, loss_difference, next_batch, shared_direction, step_settings,
)


class ZOClient:
    def __init__(self, client_id, loader, model, config, device):
        self.client_id = client_id
        self.loader = loader
        self.iterator = iter(loader)
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.sample_count = len(loader.dataset)
        self.sample_weight = self.sample_count if config.zo_weighting == 'sample_mean' else 1
        self.round_id = 0
        self.query_time_seconds = 0.0
        self._direction = None
        self._queried_round = None

    def prepare_upload(self, round_id, transport):
        if round_id != self.round_id + 1 or self._queried_round == round_id:
            raise ValueError('ZO client query round is out of order or repeated.')
        (inputs, targets), self.iterator = next_batch(self.loader, self.iterator)
        direction = shared_direction(self.model, self.config.seed, round_id)
        _, mu = step_settings(self.config, round_id)
        start = time.perf_counter()
        difference = loss_difference(
            self.model, inputs.to(self.device), targets.to(self.device), direction, mu,
        )
        self.query_time_seconds = time.perf_counter() - start
        upload = transport.prepare(difference, self.sample_weight, self.client_id, round_id)
        self._direction = direction
        self._queried_round = round_id
        # No model state, perturbation vector, or individual loss crosses this API.
        return upload

    def receive_broadcast(self, wire, transport):
        round_id, scalar = transport.decode_broadcast(wire)
        if round_id != self.round_id + 1:
            raise ValueError('ZO client broadcast is out of order or repeated.')
        direction = self._direction
        if direction is None:
            direction = shared_direction(self.model, self.config.seed, round_id)
        lr, _ = step_settings(self.config, round_id)
        apply_scalar_update(self.model, direction, scalar, lr)
        self.round_id = round_id
        self._direction = None
        self._queried_round = None
