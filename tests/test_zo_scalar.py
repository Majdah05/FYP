import builtins
import copy
import json
import math
import random
import tempfile

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

import main as experiment
from federated_learning.config import ExperimentConfig, parse_config
from federated_learning.datasets.partition import partition_dataset
from federated_learning.encryption.interface import EncryptedUpdate
from federated_learning.federated.server import run_federated_training
from federated_learning.federated.zo_client import ZOClient
from federated_learning.federated.zo_protocol import (
    BROADCAST_HEADER, UPLOAD_HEADER, ScalarCodec, ScalarTransport,
)
from federated_learning.training.zo import (
    apply_scalar_update, loss_difference, shared_direction, train_centralized_zo,
)


AGGREGATIONS = ['plaintext', pytest.param('ckks', marks=pytest.mark.he)]


def enable_he(aggregation, tmp_path, monkeypatch):
    if aggregation == 'ckks':
        pytest.importorskip('tenseal.sealapi')
        monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))


def reject_backward(*args, **kwargs):
    raise AssertionError('Scalar ZO must not call backward().')


def dataset():
    x = torch.tensor([[1., 0.], [0., 1.], [-1., -1.], [2., 0.], [0., 2.], [-2., -2.],
                      [0.5, 0.], [0., 0.5], [-0.5, -0.5], [1.5, 0.], [0., 1.5], [-1.5, -1.5]])
    return TensorDataset(x, torch.arange(len(x)) % 3)


class Factory:
    def __init__(self, data):
        self.data = data

    def get_labels(self):
        return self.data.tensors[1].numpy()

    def create_subset(self, indices):
        return DataLoader(Subset(self.data, indices), batch_size=4)


def config(**kwargs):
    values = dict(gradient_method='zo', num_clients=3, rounds=3, lr=0.005, device='cpu')
    values.update(kwargs)
    return ExperimentConfig(**values)


@pytest.mark.parametrize('method', ['backprop', 'zo'])
@pytest.mark.parametrize('aggregation', ['plaintext', 'ckks'])
def test_modes_parse_independently(method, aggregation):
    result = parse_config(['--gradient_method', method, '--aggregation', aggregation])
    assert result.gradient_method == method and result.aggregation == aggregation
    assert parse_config([]).gradient_method == 'backprop'


def test_zo_yaml_and_cli_overrides(tmp_path):
    path = tmp_path / 'run.yaml'
    path.write_text('gradient_method: zo\nzo_mu: 0.02\nzo_packet_loss: 0.1\n'
                    'zo_quantization_bits: 8\naggregation: plaintext\n', encoding='utf-8')
    result = parse_config(['--config', str(path), '--zo_packet_loss', '0', '--aggregation', 'ckks'])
    assert result.zo_mu == 0.02 and result.zo_packet_loss == 0
    assert result.zo_quantization_bits == 8 and result.aggregation == 'ckks'


@pytest.mark.parametrize('field,value', [
    ('gradient_method', 'unknown'), ('optimizer', 'adam'), ('zo_mu', 0), ('zo_mu', float('nan')),
    ('zo_mu', True), ('zo_mu_decay', -1), ('zo_lr_decay', float('inf')),
    ('zo_packet_loss', -0.1), ('zo_packet_loss', 1.1), ('zo_quantization_bits', 1),
    ('zo_quantization_bits', True), ('zo_quantization_bits', 17), ('zo_weighting', 'wrong'),
    ('zo_tx_j_per_bit', -1), ('zo_tx_j_per_bit', 1e-9),
])
def test_invalid_zo_settings(field, value):
    with pytest.raises(ValueError):
        config(**{field: value}).validate()


@pytest.mark.parametrize('bits', [0, 2, 8, 16])
def test_scalar_codec_round_trip_and_quantization(bits):
    codec = ScalarCodec(bits)
    rng = random.Random(4)
    for value in (0., 1., -1., 0.003, -123.5, 1e-20):
        wire = codec.encode(value, rng)
        assert len(wire) == codec.size
        result = codec.decode(wire)
        if bits == 0 or value == 0:
            assert result == value
        else:
            bound = 2 * abs(value) / ((1 << (bits - 1)) - 1)
            assert abs(result - value) <= bound
    with pytest.raises(ValueError):
        codec.encode(float('nan'), rng)
    with pytest.raises(ValueError):
        codec.decode(b'bad-length')


def test_stochastic_quantizer_is_unbiased_empirically():
    codec = ScalarCodec(3)
    rng = random.Random(129)
    values = [codec.decode(codec.encode(0.37, rng)) for _ in range(20000)]
    assert sum(values) / len(values) == pytest.approx(0.37, abs=0.002)


def test_shared_direction_does_not_consume_global_rng_and_varies_by_round():
    torch.manual_seed(8)
    model = nn.Linear(8, 4)
    before = torch.get_rng_state()
    first = shared_direction(model, 12, 1)
    again = shared_direction(copy.deepcopy(model), 12, 1)
    later = shared_direction(model, 12, 2)
    assert torch.equal(before, torch.get_rng_state())
    assert all(torch.equal(a, b) for a, b in zip(first, again))
    assert any(not torch.equal(a, b) for a, b in zip(first, later))
    assert all(set(z.flatten().tolist()) <= {-1., 1.} for z in first)


def test_probes_restore_weights_buffers_and_mixed_training_modes(monkeypatch):
    model = nn.Sequential(nn.Linear(2, 3), nn.BatchNorm1d(3), nn.Dropout(0.5))
    model.train()
    model[1].eval()
    before = copy.deepcopy(model.state_dict())
    modes = [m.training for m in model.modules()]
    x, y = dataset().tensors
    direction = shared_direction(model, 42, 1)
    monkeypatch.setattr(torch.Tensor, 'backward', reject_backward)
    first = loss_difference(model, x, y, direction, 0.01)
    torch.manual_seed(998)
    second = loss_difference(model, x, y, direction, 0.01)
    assert first == second
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert [m.training for m in model.modules()] == modes
    assert all(p.grad is None for p in model.parameters())


def test_failed_probe_restores_exact_state():
    class FailingModel(nn.Linear):
        def forward(self, x):
            self.calls = getattr(self, 'calls', 0) + 1
            if self.calls == 2:
                raise RuntimeError('failed probe')
            return super().forward(x)

    model = FailingModel(2, 3)
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(RuntimeError, match='failed probe'):
        loss_difference(model, *dataset().tensors, shared_direction(model, 1, 1), 0.1)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


@pytest.mark.parametrize('aggregation', AGGREGATIONS)
@pytest.mark.parametrize('weighting', ['uniform_sum', 'sample_mean'])
def test_scalar_aggregation_matches_objective_and_frame_validation(
        aggregation, weighting, tmp_path, monkeypatch):
    enable_he(aggregation, tmp_path, monkeypatch)
    transport = ScalarTransport(config(aggregation=aggregation, zo_weighting=weighting))
    counts = [1, 1] if weighting == 'uniform_sum' else [2, 5]
    uploads = [transport.prepare(value, count, i, 1) for i, (value, count) in
               enumerate(zip((0.25, -0.125), counts))]
    decoded = transport.decode_upload(uploads[0].wire)[3]
    assert isinstance(decoded, EncryptedUpdate) if aggregation == 'ckks' else isinstance(decoded, float)
    result, _ = transport.aggregate(1, uploads, list(enumerate(counts)), uploads)
    expected = 3 * (0.25 - 0.125) / 2 if weighting == 'uniform_sum' else (2*0.25 - 5*0.125) / 7
    assert result == pytest.approx(expected, abs=1e-6)
    with pytest.raises(ValueError, match='replay'):
        transport.aggregate(1, uploads, list(enumerate(counts)), uploads)
    with pytest.raises(ValueError):
        transport.decode_upload(uploads[0].wire[:-1])
    with pytest.raises(ValueError):
        transport.aggregate(2, uploads, list(enumerate(counts)), uploads)


def test_duplicate_roster_and_broadcast_replays_rejected():
    cfg = config()
    transport = ScalarTransport(cfg)
    upload = transport.prepare(0.1, 1, 0, 1)
    with pytest.raises(ValueError, match='roster'):
        transport.aggregate(1, [upload, upload], [(0, 1), (0, 1)], [upload, upload])
    client = ZOClient(0, DataLoader(dataset(), batch_size=4), nn.Linear(2, 3), cfg, 'cpu')
    client.prepare_upload(1, transport)
    with pytest.raises(ValueError, match='repeated'):
        client.prepare_upload(1, transport)
    wire = transport.broadcast(1, 0.1)
    client.receive_broadcast(wire, transport)
    with pytest.raises(ValueError, match='repeated'):
        client.receive_broadcast(wire, transport)
    with pytest.raises(ValueError):
        client.receive_broadcast(transport.broadcast(3, 0.1), transport)


def test_one_round_matches_independent_paper_update(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.Tensor, 'backward', reject_backward)
    torch.manual_seed(71)
    model = nn.Linear(2, 3)
    initial = copy.deepcopy(model)
    cfg = config(rounds=1, num_clients=2, zo_lr_decay=0, zo_mu_decay=0, lr=0.05)
    data = dataset()
    direction = shared_direction(initial, cfg.seed, 1)
    partitions = partition_dataset(data.tensors[1].numpy(), 2, 'iid', seed=cfg.seed)
    differences = []
    for indices in partitions:
        x, y = next(iter(Factory(data).create_subset(indices)))
        values = []
        for sign in (1, -1):
            perturbed = copy.deepcopy(initial)
            with torch.no_grad():
                for p, z in zip(perturbed.parameters(), direction):
                    p.add_(z, alpha=sign * cfg.zo_mu)
                values.append(nn.CrossEntropyLoss()(perturbed(x), y).item())
        differences.append(values[0] - values[1])
    expected = copy.deepcopy(initial)
    with torch.no_grad():
        for p, z in zip(expected.parameters(), direction):
            p.add_(z, alpha=-cfg.lr * sum(differences))
    actual, _ = run_federated_training(Factory(data), DataLoader(data, batch_size=4), cfg, tmp_path, model)
    assert all(torch.allclose(actual.state_dict()[k], v, atol=1e-7) for k, v in expected.state_dict().items())


@pytest.mark.parametrize('aggregation', AGGREGATIONS)
@pytest.mark.parametrize('distribution', ['iid', 'non_iid'])
@pytest.mark.parametrize('bits', [0, 8])
def test_models_stay_synchronized_with_partial_participation_and_drops(
        aggregation, distribution, bits, tmp_path, monkeypatch):
    enable_he(aggregation, tmp_path, monkeypatch)
    monkeypatch.setattr(torch.Tensor, 'backward', reject_backward)
    import federated_learning.federated.zo_server as server
    replicas = []

    class RecordingClient(ZOClient):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            replicas.append(self)

    monkeypatch.setattr(server, 'ZOClient', RecordingClient)
    # Any full-model reload after setup would violate the scalar-only protocol.
    monkeypatch.setattr(nn.Module, 'load_state_dict', lambda *a, **kw: pytest.fail('Unexpected model reload'))
    cfg = config(aggregation=aggregation, distribution=distribution, zo_quantization_bits=bits,
                 rounds=4, client_fraction=2/3, zo_packet_loss=0.4)
    data = dataset()
    model, history = run_federated_training(
        Factory(data), DataLoader(data, batch_size=4), cfg, tmp_path, nn.Linear(2, 3),
    )
    assert len(history) == 4
    for client in replicas:
        assert client.round_id == 4
        assert all(torch.equal(client.model.state_dict()[k], v) for k, v in model.state_dict().items())
    assert all(row['model_upload_values'] == row['model_download_values'] == 0 for row in history)
    assert all(row['zo_forward_queries'] == 4 for row in history)
    assert all(len(row['selected_client_ids']) == 2 for row in history)
    checkpoint = torch.load(tmp_path / 'checkpoint_round_4.pt', weights_only=False)
    assert checkpoint['config']['gradient_method'] == 'zo'
    assert checkpoint['config']['zo_quantization_bits'] == bits
    if aggregation == 'ckks':
        assert all(row['he_ciphertext_count'] == 2 for row in history)
        assert all(row['he_ciphertext_upload_bytes'] > 0 for row in history)


@pytest.mark.parametrize('aggregation', AGGREGATIONS)
def test_all_uploads_lost_skips_update_but_counts_attempts(aggregation, tmp_path, monkeypatch):
    enable_he(aggregation, tmp_path, monkeypatch)
    initial = nn.Linear(2, 3)
    before = copy.deepcopy(initial.state_dict())
    cfg = config(aggregation=aggregation, zo_packet_loss=1)
    data = dataset()
    model, history = run_federated_training(
        Factory(data), DataLoader(data, batch_size=4), cfg, tmp_path, initial,
    )
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert all(row['skipped_update'] and row['received_upload_bytes'] == 0 for row in history)
    assert all(row['client_upload_bytes'] > 0 and row['server_download_bytes'] > 0 for row in history)
    if aggregation == 'ckks':
        assert all(row['he_encryption_time_seconds'] > 0 for row in history)
        assert all(row['he_aggregate_ciphertext_count'] == 0 for row in history)


def test_message_size_independent_of_model_dimension_and_setup_counted_once(tmp_path):
    data = dataset()
    histories = []
    for width in (4, 128):
        model = nn.Sequential(nn.Linear(2, width), nn.ReLU(), nn.Linear(width, 3))
        _, history = run_federated_training(
            Factory(data), DataLoader(data, batch_size=4), config(rounds=2), tmp_path / str(width), model,
        )
        histories.append(history)
    for history in histories:
        assert history[0]['communication_setup_bytes'] > 0
        assert history[1]['communication_setup_bytes'] == 0
        assert history[1]['client_upload_bytes'] == 3 * (UPLOAD_HEADER.size + 8)
        assert history[1]['server_broadcast_bytes'] == BROADCAST_HEADER.size + 8
        assert history[1]['server_download_bytes'] == 3 * (BROADCAST_HEADER.size + 8)
        assert history[1]['communication_cumulative_bytes'] == sum(row['communication_volume_bytes'] for row in history)
    assert histories[0][1]['communication_steady_state_bytes'] == histories[1][1]['communication_steady_state_bytes']
    assert histories[0][0]['communication_setup_bytes'] < histories[1][0]['communication_setup_bytes']


def test_optional_communication_energy_estimate(tmp_path):
    data = dataset()
    cfg = config(rounds=1, zo_tx_j_per_bit=1e-9, zo_rx_j_per_bit=2e-9)
    _, history = run_federated_training(
        Factory(data), DataLoader(data, batch_size=4), cfg, tmp_path, nn.Linear(2, 3),
    )
    row = history[0]
    expected = 8 * (row['client_upload_bytes']*1e-9 +
                    (row['server_download_bytes'] + row['communication_setup_bytes'])*2e-9)
    assert row['client_communication_energy_estimate_j'] == pytest.approx(expected)
    assert 'excludes computation' in row['energy_basis']


@pytest.mark.he
def test_encrypted_scalar_trajectory_matches_plaintext(tmp_path, monkeypatch):
    enable_he('ckks', tmp_path, monkeypatch)
    torch.manual_seed(22)
    initial = nn.Linear(2, 3)
    data = dataset()
    models = []
    for aggregation in ('plaintext', 'ckks'):
        torch.manual_seed(10)
        model, _ = run_federated_training(
            Factory(data), DataLoader(data, batch_size=4), config(aggregation=aggregation),
            tmp_path / aggregation, copy.deepcopy(initial),
        )
        models.append(model.state_dict())
    assert all(torch.allclose(models[0][k], models[1][k], atol=1e-6, rtol=1e-6) for k in models[0])


def test_plaintext_has_no_optional_he_dependency(tmp_path, monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == 'tenseal' or name.startswith('tenseal.'):
            raise AssertionError('Unexpected HE import')
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', guarded)
    monkeypatch.setattr(torch.Tensor, 'backward', reject_backward)
    data = dataset()
    run_federated_training(Factory(data), DataLoader(data, batch_size=4), config(rounds=1),
                           tmp_path, nn.Linear(2, 3))


def test_actual_pathmnist_cnn_uses_two_queries_and_scalar_payload(monkeypatch):
    from federated_learning.models.cnn import PathMNISTCNN
    monkeypatch.setattr(torch.Tensor, 'backward', reject_backward)
    torch.manual_seed(5)
    cfg = config(num_clients=1, rounds=1)
    model = PathMNISTCNN()
    data = TensorDataset(torch.randn(2, 3, 28, 28), torch.tensor([0, 1]))
    client = ZOClient(0, DataLoader(data, batch_size=2), model, cfg, 'cpu')
    transport = ScalarTransport(cfg)
    before = copy.deepcopy(model.state_dict())
    upload = client.prepare_upload(1, transport)
    assert len(upload.wire) == UPLOAD_HEADER.size + 8
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    scalar, _ = transport.aggregate(1, [upload], [(0, 1)], [upload])
    client.receive_broadcast(transport.broadcast(1, scalar), transport)
    assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())


@pytest.mark.he
def test_actual_cnn_encrypts_one_scalar_not_its_model(tmp_path, monkeypatch):
    from federated_learning.models.cnn import PathMNISTCNN
    enable_he('ckks', tmp_path, monkeypatch)
    monkeypatch.setattr(torch.Tensor, 'backward', reject_backward)
    cfg = config(num_clients=1, rounds=1, aggregation='ckks')
    data = TensorDataset(torch.randn(2, 3, 28, 28), torch.tensor([0, 1]))
    client = ZOClient(0, DataLoader(data, batch_size=2), PathMNISTCNN(), cfg, 'cpu')
    transport = ScalarTransport(cfg)
    upload = client.prepare_upload(1, transport)
    update = transport.decode_upload(upload.wire)[3]
    assert isinstance(update, EncryptedUpdate)
    assert len(update.schema) == 1 and update.schema[0].name == 'value'
    assert update.schema[0].numel == 1 and len(update.chunks) == 1
    assert update.chunk_lengths == (1,)
    scalar, metrics = transport.aggregate(1, [upload], [(0, 1)], [upload])
    client.receive_broadcast(transport.broadcast(1, scalar), transport)
    assert metrics['he_ciphertext_count'] == 1
    assert all(torch.isfinite(value).all() for value in client.model.state_dict().values())


def test_frozen_parameters_are_neither_perturbed_nor_updated():
    model = nn.Linear(2, 3)
    model.bias.requires_grad_(False)
    before = model.bias.detach().clone()
    direction = shared_direction(model, 1, 1)
    assert len(direction) == 1
    difference = loss_difference(model, *dataset().tensors, direction, 0.01)
    apply_scalar_update(model, direction, difference, 0.005)
    assert torch.equal(before, model.bias) and model.bias.grad is None


@pytest.mark.parametrize('aggregation', AGGREGATIONS)
def test_main_runs_scalar_fl_and_centralized_zo(aggregation, tmp_path, monkeypatch):
    enable_he(aggregation, tmp_path, monkeypatch)
    data = dataset()
    data.labels = data.tensors[1].numpy()
    loader = DataLoader(data, batch_size=4)
    bundle = dict(train_dataset=data, train_loader=loader, val_loader=loader, test_loader=loader)
    monkeypatch.setattr(experiment, 'load_pathmnist_data', lambda **kw: bundle)
    monkeypatch.setattr(experiment, 'initialize_global_model', lambda *a, **kw: nn.Linear(2, 3))
    monkeypatch.setattr(experiment, 'plot_round_metric', lambda *a, **kw: None)
    monkeypatch.setattr(torch.Tensor, 'backward', reject_backward)
    monkeypatch.setattr('sys.argv', ['main.py', '--gradient_method', 'zo', '--aggregation', aggregation,
                                   '--num_clients', '3', '--rounds', '2', '--device', 'cpu',
                                   '--smoke_test', '--output_dir', str(tmp_path / 'run')])
    experiment.main()
    output = tmp_path / 'run' / 'experiment_001'
    centralized = json.loads((output / 'centralized_baseline.json').read_text())
    assert len(centralized['history']) == 2
    assert centralized['history'][0]['forward_queries'] == 6
    assert (output / 'federated_test_metrics.json').exists()
    saved = json.loads((output / 'experiment_config.json').read_text())
    assert saved['protocol']['scalar'] == 'raw two-point loss difference; no division by 2*mu'
    assert saved['aggregation']['aggregation'] == aggregation


@pytest.mark.he
def test_existing_paired_comparison_harness_with_scalar_protocol(tmp_path, monkeypatch):
    import scripts.compare_he as comparison
    enable_he('ckks', tmp_path, monkeypatch)
    data = dataset()
    data.labels = data.tensors[1].numpy()
    loader = DataLoader(data, batch_size=4)
    bundle = dict(train_dataset=data, train_loader=loader, val_loader=loader, test_loader=loader)
    monkeypatch.setattr(comparison, 'load_pathmnist_data', lambda *a, **kw: bundle)
    monkeypatch.setattr(comparison, 'initialize_global_model', lambda *a, **kw: nn.Linear(2, 3))
    monkeypatch.setattr(torch.Tensor, 'backward', reject_backward)
    folder = tmp_path / 'paired'
    histories = comparison.run_pair(config(rounds=2, zo_quantization_bits=8, zo_packet_loss=0.2), folder)
    assert histories['plaintext'][0]['plaintext_float_upload_bytes_estimate'] == 24
    assert all(a['received_client_ids'] == b['received_client_ids']
               for a, b in zip(histories['plaintext'], histories['ckks']))
    assert (folder / 'communication_upload.png').exists()
    assert (folder / 'crypto_time.png').exists()
