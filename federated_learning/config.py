from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExperimentConfig:
    dataset: str = 'pathmnist'
    num_clients: int = 5
    rounds: int = 20
    local_epochs: int = 2
    batch_size: int = 64
    lr: float = 0.01
    momentum: float = 0.9
    optimizer: str = 'sgd'
    gradient_method: str = 'backprop'
    zo_mu: float = 0.01
    zo_lr_decay: float = 0.5
    zo_mu_decay: float = 0.25
    zo_weighting: str = 'uniform_sum'
    zo_quantization_bits: int = 0
    zo_packet_loss: float = 0.0
    zo_tx_j_per_bit: float | None = None
    zo_rx_j_per_bit: float | None = None
    distribution: str = 'iid'
    dirichlet_alpha: float = 0.5
    client_fraction: float = 1.0
    model: str = 'cnn'
    seed: int = 42
    device: str = 'auto'
    output_dir: str = 'results'
    save_checkpoints: bool = True
    smoke_test: bool = False
    dataset_path: str | None = None
    aggregation: str = 'plaintext'
    he_backend: str = 'tenseal_seal'
    ckks_poly_modulus_degree: int = 8192
    ckks_coeff_mod_bit_sizes: list[int] = field(default_factory=lambda: [60, 40, 40, 60])
    ckks_global_scale_power: int = 40
    ckks_chunk_size: int | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        valid_datasets = {'pathmnist', 'ids'}
        if self.dataset not in valid_datasets:
            raise ValueError(f"Unsupported dataset '{self.dataset}'. Allowed: {sorted(valid_datasets)}")
        if self.num_clients <= 0:
            raise ValueError('num_clients must be positive.')
        if self.rounds <= 0:
            raise ValueError('rounds must be positive.')
        if self.local_epochs <= 0:
            raise ValueError('local_epochs must be positive.')
        if self.batch_size <= 0:
            raise ValueError('batch_size must be positive.')
        if self.lr <= 0:
            raise ValueError('lr must be positive.')
        if not (0 <= self.momentum < 1):
            raise ValueError('momentum must be in [0,1).')
        if self.optimizer.lower() not in {'sgd', 'adam'}:
            raise ValueError("optimizer must be 'sgd' or 'adam'.")
        if self.gradient_method not in {'backprop', 'zo'}:
            raise ValueError("gradient_method must be 'backprop' or 'zo'.")
        if self.gradient_method == 'zo' and self.optimizer.lower() != 'sgd':
            raise ValueError('Shared-direction ZO uses the paper gradient-descent update; choose optimizer=sgd.')
        for name in ('zo_mu', 'zo_lr_decay', 'zo_mu_decay', 'zo_packet_loss',
                     'zo_tx_j_per_bit', 'zo_rx_j_per_bit'):
            value = getattr(self, name)
            if value is None and name in {'zo_tx_j_per_bit', 'zo_rx_j_per_bit'}:
                continue
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f'{name} must be a finite number.')
            if value < 0 or (name == 'zo_mu' and value == 0):
                raise ValueError(f'{name} must be {"positive" if name == "zo_mu" else "nonnegative"}.')
        if self.zo_packet_loss > 1:
            raise ValueError('zo_packet_loss must be in [0, 1].')
        if type(self.zo_quantization_bits) is not int or self.zo_quantization_bits not in {0, *range(2, 17)}:
            raise ValueError('zo_quantization_bits must be 0 (disabled) or an integer in [2, 16].')
        if self.zo_weighting not in {'uniform_sum', 'sample_mean'}:
            raise ValueError("zo_weighting must be 'uniform_sum' or 'sample_mean'.")
        if (self.zo_tx_j_per_bit is None) != (self.zo_rx_j_per_bit is None):
            raise ValueError('Supply both zo_tx_j_per_bit and zo_rx_j_per_bit, or neither.')
        if self.gradient_method == 'zo' and not math.isfinite(self.lr):
            raise ValueError('ZO lr must be finite and positive.')
        if self.distribution not in {'iid', 'non_iid'}:
            raise ValueError("distribution must be 'iid' or 'non_iid'.")
        if not (0 < self.client_fraction <= 1):
            raise ValueError('client_fraction must be in (0,1].')
        if self.dirichlet_alpha <= 0:
            raise ValueError('dirichlet_alpha must be positive.')
        if self.model not in {'cnn', 'mlp'}:
            raise ValueError("model must be 'cnn' or 'mlp'.")
        if self.device not in {'cpu', 'cuda', 'auto'}:
            raise ValueError("device must be 'cpu', 'cuda', or 'auto'.")
        if not isinstance(self.aggregation, str) or self.aggregation not in {'plaintext', 'ckks'}:
            raise ValueError("aggregation must be 'plaintext' or 'ckks'.")
        if self.he_backend != 'tenseal_seal':
            raise ValueError("he_backend must be 'tenseal_seal'.")
        # Structural checks need no optional library; SEAL validates TC128 at initialization.
        from federated_learning.encryption.ckks_context import validate_parameters
        validate_parameters(self.ckks_poly_modulus_degree, self.ckks_coeff_mod_bit_sizes,
                            self.ckks_global_scale_power, self.ckks_chunk_size)


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f'YAML config not found: {config_path}')
    with config_path.open('r', encoding='utf-8') as fh:
        value = yaml.safe_load(fh)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError('YAML experiment configuration must be a mapping.')
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Configurable federated learning baseline using FedAvg.')
    parser.add_argument('--dataset', type=str, default='pathmnist', choices=['pathmnist', 'ids'])
    parser.add_argument('--num_clients', type=int, default=5)
    parser.add_argument('--rounds', type=int, default=20)
    parser.add_argument('--local_epochs', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--optimizer', type=str, default='sgd', choices=['sgd', 'adam'])
    parser.add_argument('--gradient_method', choices=['backprop', 'zo'],
                        help='Local backpropagation/FedAvg (default), or synchronized scalar-communication ZO.')
    parser.add_argument('--zo_mu', type=float, help='Initial ZO perturbation size (default: 0.01).')
    parser.add_argument('--zo_lr_decay', type=float, help='ZO learning-rate decay exponent (default: 0.5).')
    parser.add_argument('--zo_mu_decay', type=float, help='ZO perturbation decay exponent (default: 0.25).')
    parser.add_argument('--zo_weighting', choices=['uniform_sum', 'sample_mean'],
                        help='Paper client-sum objective (default), or sample-weighted mean adaptation.')
    parser.add_argument('--zo_quantization_bits', type=int,
                        help='Stochastic scalar mantissa bits: 0 disables; otherwise 2..16.')
    parser.add_argument('--zo_packet_loss', type=float, help='Independent uplink drop probability (default: 0).')
    parser.add_argument('--zo_tx_j_per_bit', type=float, help='Optional client transmission energy coefficient.')
    parser.add_argument('--zo_rx_j_per_bit', type=float, help='Optional client reception energy coefficient.')
    parser.add_argument('--distribution', type=str, default='iid', choices=['iid', 'non_iid'])
    parser.add_argument('--dirichlet_alpha', type=float, default=0.5)
    parser.add_argument('--client_fraction', type=float, default=1.0)
    parser.add_argument('--model', type=str, default='cnn', choices=['cnn', 'mlp'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--output_dir', type=str, default='results')
    parser.add_argument('--save_checkpoints', action='store_true')
    parser.add_argument('--smoke_test', action='store_true')
    parser.add_argument('--config', type=str, default=None, help='Optional YAML config file to load before CLI overrides.')
    parser.add_argument('--dataset_path', type=str, default=None, help='Optional dataset path for custom IDS datasets.')
    parser.add_argument('--aggregation', choices=['plaintext', 'ckks'])
    parser.add_argument('--he_backend', choices=['tenseal_seal'])
    parser.add_argument('--ckks_poly_modulus_degree', type=int)
    parser.add_argument('--ckks_coeff_mod_bit_sizes', type=int, nargs='+', help='Space-separated modulus bit sizes.')
    parser.add_argument('--ckks_global_scale_power', type=int)
    parser.add_argument('--ckks_chunk_size', type=int)
    parser.add_argument('--no-save_checkpoints', dest='save_checkpoints', action='store_false')
    parser.add_argument('--no-smoke_test', dest='smoke_test', action='store_false')
    # Only explicitly supplied CLI values override YAML/dataclass defaults.
    for action in parser._actions:
        if action.dest != 'help':
            action.default = argparse.SUPPRESS
    return parser


def merge_config(cli_args: argparse.Namespace, yaml_data: dict[str, Any] | None = None) -> ExperimentConfig:
    base = yaml_data or {}
    merged = {**base, **vars(cli_args)}
    if 'config' in merged:
        merged.pop('config', None)
    unknown = set(merged) - set(ExperimentConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f'Unknown experiment configuration keys: {sorted(unknown)}')
    cfg = ExperimentConfig(**merged)
    cfg.validate()
    return cfg


def parse_config(argv: list[str] | None = None) -> ExperimentConfig:
    parser = build_parser()
    args = parser.parse_args(argv)
    yaml_data = load_yaml_config(args.config) if getattr(args, 'config', None) else {}
    return merge_config(args, yaml_data)
