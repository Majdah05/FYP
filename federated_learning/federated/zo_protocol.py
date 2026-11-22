"""Scalar messages and existing single-key CKKS for shared-direction ZO.

The binary frames define the application payload counted by the simulation.
They do not include TCP/TLS framing or implement network transport.
"""
from __future__ import annotations

import math
import random
import struct
from dataclasses import dataclass

import torch

from federated_learning.encryption.interface import EncryptedUpdate, HEMetrics
from federated_learning.training.zo import stream_seed
from .strategies import create_aggregation_strategy


UPLOAD_HEADER = struct.Struct('!4sQQQBB')
BROADCAST_HEADER = struct.Struct('!4sQ')
CHUNK_HEADER = struct.Struct('!II')


class ScalarCodec:
    """Unbiased stochastic scalar quantization with a transmitted exponent.

    A signed b-bit mantissa is stochastically rounded; its int16 exponent uses
    two extra bytes. No clipping is used. Disabled quantization uses float64.
    """
    def __init__(self, bits=0):
        if type(bits) is not int or bits not in {0, *range(2, 17)}:
            raise ValueError('Scalar quantization bits must be 0 or 2..16.')
        self.bits = bits
        self.size = 8 if bits == 0 else 2 + (bits + 7) // 8

    def encode(self, value, rng):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError('Scalar payload must be finite.')
        if not self.bits:
            return struct.pack('!d', value)
        mantissa, exponent = math.frexp(value)
        levels = (1 << (self.bits - 1)) - 1
        scaled = abs(mantissa) * levels
        lower = math.floor(scaled)
        code = lower + int(rng.random() < scaled - lower)
        if mantissa < 0:
            code = -code
        payload = struct.pack('!h', exponent) + code.to_bytes(self.size - 2, 'big', signed=True)
        self.decode(payload)  # Reject rounding that would overflow float64.
        return payload

    def decode(self, payload):
        if len(payload) != self.size:
            raise ValueError('Invalid scalar payload length.')
        if not self.bits:
            value, = struct.unpack('!d', payload)
        else:
            exponent, = struct.unpack('!h', payload[:2])
            code = int.from_bytes(payload[2:], 'big', signed=True)
            levels = (1 << (self.bits - 1)) - 1
            if abs(code) > levels or not -1073 <= exponent <= 1024:
                raise ValueError('Invalid quantized scalar.')
            try:
                value = math.ldexp(code / levels, exponent)
            except OverflowError as exc:
                raise ValueError('Quantized scalar overflows float64.') from exc
        if not math.isfinite(value):
            raise ValueError('Scalar payload must be finite.')
        return value


@dataclass(frozen=True)
class PreparedUpload:
    wire: bytes
    he_metrics: HEMetrics


class ScalarTransport:
    """Coordinator around a public-only encoder/server and trusted decryptor."""
    def __init__(self, config):
        self.config = config
        self.codec = ScalarCodec(config.zo_quantization_bits)
        self.schema_state = {'value': torch.zeros(1, dtype=torch.float64)}
        self.strategy = create_aggregation_strategy(config, self.schema_state)
        self.encrypted = self.strategy.client_encoder is not None
        self.metadata = dict(self.strategy.metadata)
        self.metadata.update(protocol='shared_direction_scalar', objective=config.zo_weighting,
                             scalar_quantization_bits=self.codec.bits,
                             cryptographic_scope='existing single-key trusted-decryptor CKKS; no xMK or OTA')
        self._last_round = 0

    def prepare(self, difference, sample_weight, client_id, round_id):
        if type(sample_weight) is not int or not 0 < sample_weight <= 2**53:
            raise ValueError('Scalar sample weight must be a positive integer no larger than 2**53.')
        rng = random.Random(stream_seed(self.config.seed, 'uplink-quantization', round_id, client_id))
        quantized = self.codec.encode(difference, rng)
        header = UPLOAD_HEADER.pack(b'ZOU1', round_id, client_id, sample_weight,
                                    int(self.encrypted), self.codec.bits)
        if not self.encrypted:
            return PreparedUpload(header + quantized, HEMetrics())
        encoder = self.strategy.client_encoder
        encoder.participant_count = self.config.num_clients
        update, metrics = encoder.prepare(
            {'value': torch.tensor([self.codec.decode(quantized)], dtype=torch.float64)},
            sample_weight, client_id, round_id,
        )
        body = bytes.fromhex(update.context_id) + struct.pack('!H', len(update.chunks))
        for length, chunk in zip(update.chunk_lengths, update.chunks):
            body += CHUNK_HEADER.pack(length, len(chunk)) + chunk
        return PreparedUpload(header + body, metrics)

    def decode_upload(self, wire):
        if len(wire) < UPLOAD_HEADER.size:
            raise ValueError('Truncated scalar upload.')
        magic, round_id, client_id, count, encrypted, bits = UPLOAD_HEADER.unpack_from(wire)
        if (magic != b'ZOU1' or encrypted != int(self.encrypted) or bits != self.codec.bits
                or not 0 <= client_id < self.config.num_clients or not 0 < count <= 2**53):
            raise ValueError('Invalid scalar upload metadata.')
        body = wire[UPLOAD_HEADER.size:]
        if not self.encrypted:
            return round_id, client_id, count, self.codec.decode(body)
        if len(body) < 34:
            raise ValueError('Truncated encrypted scalar upload.')
        context_id = body[:32].hex()
        chunks_count, = struct.unpack_from('!H', body, 32)
        if chunks_count != 1:
            raise ValueError('An encrypted scalar must occupy exactly one CKKS chunk.')
        offset, chunks, lengths = 34, [], []
        for _ in range(chunks_count):
            if len(body) < offset + CHUNK_HEADER.size:
                raise ValueError('Truncated ciphertext header.')
            length, byte_count = CHUNK_HEADER.unpack_from(body, offset)
            offset += CHUNK_HEADER.size
            if length != 1 or byte_count <= 0 or len(body) < offset + byte_count:
                raise ValueError('Invalid scalar ciphertext length.')
            chunks.append(body[offset:offset + byte_count])
            lengths.append(length)
            offset += byte_count
        if offset != len(body):
            raise ValueError('Unexpected trailing scalar payload.')
        schema = self.strategy.client_encoder.schema
        update = EncryptedUpdate(context_id, round_id, client_id, count, schema,
                                 tuple(chunks), tuple(lengths), {})
        return round_id, client_id, count, update

    def aggregate(self, round_id, received, expected, attempted):
        if round_id <= self._last_round:
            raise ValueError('Scalar aggregation round replay.')
        decoded = [self.decode_upload(upload.wire) for upload in received]
        roster = tuple((client_id, count) for _, client_id, count, _ in decoded)
        if roster != tuple(expected) or len({client for client, _ in roster}) != len(roster):
            raise ValueError('Scalar uploads do not match the received participant roster.')
        if any(r != round_id for r, _, _, _ in decoded):
            raise ValueError('Scalar upload round mismatch.')
        he = HEMetrics()
        for upload in attempted:
            he.add(upload.he_metrics)
        metrics = he.as_dict() if self.encrypted else {}
        aggregate_bytes = 0
        if not decoded:
            value = 0.0
        elif self.encrypted:
            self.strategy.begin_round(round_id, roster)
            state, metrics = self.strategy.aggregate(
                [item[3] for item in decoded], [item[2] for item in decoded],
                [upload.he_metrics for upload in attempted],
            )
            value = float(state['value'].item())
            aggregate_bytes = metrics['he_aggregate_ciphertext_bytes']
        else:
            value = math.fsum(count * scalar for _, _, count, scalar in decoded) / sum(
                item[2] for item in decoded
            )
        if self.config.zo_weighting == 'uniform_sum':
            value *= self.config.num_clients  # N/|received| times the sum, as in DZOFL.
        if self.encrypted:
            def ciphertext_bytes(uploads):
                return sum(len(chunk) for upload in uploads
                           for chunk in self.decode_upload(upload.wire)[3].chunks)
            metrics.update(he_ciphertext_upload_bytes=ciphertext_bytes(attempted),
                           he_ciphertext_received_bytes=ciphertext_bytes(received),
                           he_ciphertext_count=len(attempted),
                           he_received_ciphertext_count=len(received),
                           he_aggregate_ciphertext_bytes=aggregate_bytes,
                           he_aggregate_ciphertext_count=int(bool(decoded)),
                           he_public_context_bytes=self.metadata['he_public_context_bytes'],
                           he_traffic_basis=self.metadata['traffic_basis'])
        self._last_round = round_id
        return value, metrics

    def broadcast(self, round_id, scalar):
        rng = random.Random(stream_seed(self.config.seed, 'downlink-quantization', round_id))
        return BROADCAST_HEADER.pack(b'ZOB1', round_id) + self.codec.encode(scalar, rng)

    def decode_broadcast(self, wire):
        if len(wire) != BROADCAST_HEADER.size + self.codec.size:
            raise ValueError('Invalid scalar broadcast length.')
        magic, round_id = BROADCAST_HEADER.unpack_from(wire)
        if magic != b'ZOB1':
            raise ValueError('Invalid scalar broadcast version.')
        return round_id, self.codec.decode(wire[BROADCAST_HEADER.size:])
