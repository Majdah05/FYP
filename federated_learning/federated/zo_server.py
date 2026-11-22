"""Paper-style synchronized ZO with scalar uplink and scalar downlink."""
from __future__ import annotations

import copy
import io
import json
import random
import time
from pathlib import Path

import torch

from federated_learning.datasets.partition import partition_dataset
from federated_learning.training.evaluation import evaluate_model
from federated_learning.training.zo import apply_scalar_update, shared_direction, step_settings, stream_seed
from federated_learning.utils.logging import save_json
from .zo_client import ZOClient
from .zo_protocol import ScalarTransport


def setup_sizes(model, config, transport):
    """One initial model/config/public-context distribution to every replica."""
    buffer = io.BytesIO()
    torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, buffer)
    # Dataset partitions are local in this simulation and are not network payloads.
    settings = {
        'protocol': 'shared_direction_scalar_v1', 'seed': config.seed,
        'lr': config.lr, 'zo_mu': config.zo_mu, 'zo_lr_decay': config.zo_lr_decay,
        'zo_mu_decay': config.zo_mu_decay, 'zo_weighting': config.zo_weighting,
        'quantization_bits': config.zo_quantization_bits, 'num_clients': config.num_clients,
        'parameter_schema': [(name, list(p.shape), str(p.dtype), p.requires_grad)
                             for name, p in model.named_parameters()],
    }
    settings_bytes = len(json.dumps(settings, sort_keys=True, separators=(',', ':')).encode('utf-8'))
    public_bytes = transport.metadata.get('he_public_context_bytes', 0)
    unique_bytes = len(buffer.getvalue()) + settings_bytes + public_bytes
    return {
        'initial_model_serialized_bytes': len(buffer.getvalue()),
        'shared_settings_serialized_bytes': settings_bytes,
        'public_context_serialized_bytes': public_bytes,
        'setup_broadcast_bytes': unique_bytes,
        'setup_unicast_equivalent_download_bytes': config.num_clients * unique_bytes,
    }


def run_zo_federated_training(factory, val_loader, config, output_dir=None, global_model=None):
    from .server import _resolve_device, initialize_global_model, select_clients

    config.validate()
    device = _resolve_device(config.device)
    output = Path(output_dir or config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if global_model is None:
        global_model = initialize_global_model(config.dataset, config.model, input_dim=64, num_classes=9)
    global_model = global_model.to(device)
    start = time.perf_counter()
    transport = ScalarTransport(config)
    partitions = partition_dataset(factory.get_labels(), config.num_clients, config.distribution,
                                   config.dirichlet_alpha, config.seed)
    clients = [ZOClient(i, factory.create_subset(indices), copy.deepcopy(global_model), config, device)
               for i, indices in enumerate(partitions)]
    setup = setup_sizes(global_model, config, transport)
    protocol = {
        **transport.metadata, 'effective_optimizer': 'gradient_descent', 'effective_momentum': 0,
        'batches_per_selected_client_per_round': 1, 'forward_queries_per_selected_client': 2,
        'local_epochs_usage': 'backprop-only; ZO uses one synchronized update per round',
        'direction': 'shared Rademacher signs, regenerated from seed and round on CPU',
        'scalar': 'raw two-point loss difference; no division by 2*mu',
        'downlink': 'reliable to every client, including unselected/dropped-upload clients',
        'setup': setup,
    }
    save_json({'config': config.__dict__, 'aggregation': transport.metadata, 'protocol': protocol},
              output / 'experiment_config.json')
    cumulative = setup['setup_unicast_equivalent_download_bytes']
    history = []
    for round_id in range(1, config.rounds + 1):
        round_start = time.perf_counter()
        selected = select_clients(config.num_clients, config.client_fraction, config.seed + round_id - 1)
        drop_rng = random.Random(stream_seed(config.seed, 'packet-loss', round_id))
        uploads, received, expected, received_ids = [], [], [], []
        query_seconds = 0.0
        for client_id in selected:
            client = clients[client_id]
            upload = client.prepare_upload(round_id, transport)
            uploads.append(upload)
            query_seconds += client.query_time_seconds
            if drop_rng.random() >= config.zo_packet_loss:
                received.append(upload)
                received_ids.append(client_id)
                expected.append((client_id, client.sample_weight))
        aggregate, he_metrics = transport.aggregate(round_id, received, expected, uploads)
        broadcast = transport.broadcast(round_id, aggregate)
        _, scalar = transport.decode_broadcast(broadcast)
        # Broadcast recipients update their persistent replicas; no model reload.
        for client in clients:
            client.receive_broadcast(broadcast, transport)
        lr, mu = step_settings(config, round_id)
        apply_scalar_update(global_model, shared_direction(global_model, config.seed, round_id), scalar, lr)
        metrics = evaluate_model(global_model, val_loader, device=device)
        uplink = sum(len(item.wire) for item in uploads)
        delivered = sum(len(item.wire) for item in received)
        downlink = len(broadcast) * config.num_clients
        setup_this_round = setup['setup_unicast_equivalent_download_bytes'] if round_id == 1 else 0
        cumulative += uplink + downlink
        metrics.update({
            'round': round_id, 'gradient_method': 'zo', 'optimizer': 'gradient_descent',
            'aggregation': config.aggregation, 'participating_clients': selected,
            'selected_client_ids': selected, 'received_client_ids': received_ids,
            'dropped_client_ids': [i for i in selected if i not in received_ids],
            'skipped_update': not bool(received), 'learning_rate': lr, 'zo_mu': mu,
            'zo_weighting': config.zo_weighting, 'zo_quantization_bits': config.zo_quantization_bits,
            'zo_forward_queries': 2 * len(selected), 'zo_query_time_seconds': query_seconds,
            'zo_upload_scalar_count': len(selected), 'zo_download_scalar_count': 1,
            'model_upload_values': 0, 'model_download_values': 0,
            'client_upload_bytes': uplink, 'received_upload_bytes': delivered,
            'plaintext_float_upload_bytes_estimate': 8 * len(selected),
            'server_broadcast_bytes': len(broadcast), 'server_download_bytes': downlink,
            'communication_setup_bytes': setup_this_round,
            'communication_steady_state_bytes': uplink + downlink,
            'communication_volume_bytes': setup_this_round + uplink + downlink,
            'communication_cumulative_bytes': cumulative,
            'communication_volume_basis': 'serialized application payloads; attempted uplinks plus '
                'unicast-equivalent reliable downlinks; setup once; excludes network framing',
            'round_time_seconds': time.perf_counter() - round_start,
            'total_experiment_time_seconds': time.perf_counter() - start,
        })
        if config.zo_tx_j_per_bit is not None:
            metrics['client_communication_energy_estimate_j'] = 8 * (
                uplink * config.zo_tx_j_per_bit + (downlink + setup_this_round) * config.zo_rx_j_per_bit
            )
            metrics['energy_basis'] = (
                'configured client joules/bit; attempted uplinks and all downloads; '
                'excludes computation, encryption, server energy, and physical measurements'
            )
        metrics.update(he_metrics)
        history.append(metrics)
        if config.save_checkpoints:
            torch.save({'round': round_id, 'model_state': global_model.state_dict(),
                        'config': config.__dict__}, output / f'checkpoint_round_{round_id}.pt')
    save_json({'config': config.__dict__, 'aggregation': transport.metadata, 'protocol': protocol,
               'federated_execution_time_seconds': time.perf_counter() - start},
              output / 'experiment_config.json')
    return global_model, history
