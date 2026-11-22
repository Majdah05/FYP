# Shared-direction scalar-communication ZO

This implementation adapts the synchronized two-point ZO learning protocol from:

- [Privacy-Enhanced Zero-Order Federated Learning via xMK-CKKS over Wireless Channels](https://arxiv.org/abs/2605.30123v3), Algorithm 1.
- [Communication and Energy Efficient Federated Learning using Zero-Order Optimization Technique](https://arxiv.org/abs/2409.16456v1), Algorithm 1 (DZOFL).

It replaces the earlier client-local ZO/FedAvg extension. The new ZO protocol
uses scalar uploads and scalar broadcasts instead of full-model communication
in every round. The existing backpropagation-based SGD/Adam and CKKS FedAvg
implementations remain available.

## Four independent modes

| Gradient method | Aggregation | Client upload | Server download |
| --- | --- | --- | --- |
| `backprop` | `plaintext` | Updated model contribution | Global model |
| `backprop` | `ckks` | Encrypted model contribution | Recovered global model |
| `zo` | `plaintext` | One scalar loss difference plus metadata | One aggregate scalar plus round ID |
| `zo` | `ckks` | One encrypted scalar plus metadata | One recovered aggregate scalar plus round ID |

```bash
python main.py --optimizer sgd --aggregation plaintext
python main.py --optimizer sgd --aggregation ckks
python main.py --gradient_method zo --aggregation plaintext --lr 0.005
python main.py --gradient_method zo --aggregation ckks --lr 0.005
```

CKKS requires the existing optional HE installation. Plaintext ZO does not import
TenSEAL. The gradient method defaults to `backprop`, so existing configurations
retain their behavior. ZO requires `optimizer=sgd`, but applies the papers' direct
gradient-descent update with no momentum or Adam state. `local_epochs` and
`momentum` affect only backpropagation; they do not add local steps to ZO.

## What data passes through

1. The server partitions only the training split across logical clients. Images
   are normalized by the existing loader; labels remain local to loss evaluation.
2. Every client receives an identical initial model once. Shared setup includes
   the seed, parameter order/schema, schedules, quantizer settings, and, for CKKS,
   the public context. The secret key remains in the existing trusted-decryptor
   role. This is a single-process research simulation, not a network deployment.
3. At round `r` (starting at 1), every replica regenerates the same Rademacher
   direction `phi_r`, with independent entries in `{-1,+1}`, from a dedicated
   CPU RNG seeded by a stable hash of the experiment seed and round number.
   The signs are then transferred to the model device. Directions and full seeds
   do not need to be uploaded or broadcast each round.
4. Each selected client takes its next local minibatch and computes
   `delta_i = L_i(w_r + gamma_r*phi_r) - L_i(w_r - gamma_r*phi_r)`.
   The same minibatch is used for both evaluations. There is no `backward()`
   call, local optimizer step, or model-state upload.
5. Optional stochastic scalar quantization is applied locally. In plaintext mode
   the encoded scalar is uploaded; in CKKS mode its decoded quantized value is
   encrypted inside the client role. The encrypted message contains ciphertext
   bytes and metadata, never the individual scalar or loss values in plaintext.
6. Optional independent packet loss is applied after the upload is prepared.
   Dropped uploads still consume transmission bytes and encryption work.
7. The server aggregates received messages. The existing public-only CKKS
   aggregation role sums ciphertexts, and its trusted decryptor recovers only
   the aggregate. Plaintext mode computes the corresponding scalar aggregate.
8. The aggregate scalar is optionally quantized again and broadcast reliably to
   **every** client, including unselected clients and clients whose uploads were
   dropped. Every replica applies the same update. The coordinator also maintains
   a matching model for validation, test evaluation, and checkpoints.

```text
images + labels -> two perturbed CNN evaluations -> one loss difference
    -> optional quantization -> plaintext frame / CKKS scalar ciphertext
    -> optional uplink loss -> aggregation -> trusted recovery for CKKS
    -> scalar broadcast -> identical model update on all replicas
```

Probes run in evaluation mode, freezing dropout and BatchNorm buffers so local
data cannot make replicated buffers diverge. Parameters, buffers, and module
training modes are restored after probing, including on exceptions. Frozen
parameters are excluded from the shared direction and the update.

## Objective and schedules

By default, the papers' equal-client sum objective is used. If `R_r` contains the
successfully received clients, the aggregate is

```text
M_r = (N / |R_r|) * sum(delta_i for i in R_r)
w_(r+1) = w_r - eta_r * phi_r * Q(M_r)
eta_r = lr * r^(-zo_lr_decay)
gamma_r = zo_mu * r^(-zo_mu_decay)
```

`Q` is the optional downlink quantizer. With no received uploads, `M_r=0` and
all models remain unchanged for that round while their round counters advance.
The `N/|R_r|` correction also supports uniform partial client participation.

The scalar is the **raw loss difference**, without division by `2*gamma_r`, as
in the supplied papers. Defaults are `zo_mu=0.01`, `zo_lr_decay=0.5`, and
`zo_mu_decay=0.25`. These schedules follow the CNN experiment in the privacy
paper; the example learning rate `0.005` is an untuned starting point for PathMNIST.

`--zo_weighting sample_mean` selects an explicit adaptation: aggregate loss
differences using client dataset-size weights and normalize by the total size
of received clients. It changes the objective and is not the paper sum rule.

The centralized ZO reference takes as many minibatches per round as the scheduled
number of selected clients, makes two queries on each, and performs one update.
It uses the same schedules and objective scale but has no packet loss or
quantization. The datasets/minibatches and initializations need not be identical
to the federated run, so this is not a claim of trajectory equivalence. The
original centralized epoch-budget logic is unchanged for backpropagation.

## Quantization, dropped packets, and energy estimates

```bash
python main.py --config configs/pathmnist_iid_zo.yaml --zo_quantization_bits 8 --zo_packet_loss 0.1
python main.py --config configs/pathmnist_iid_zo.yaml --aggregation ckks --zo_quantization_bits 8
```

The digital paper permits unbiased stochastic quantization. Here an unbiased
stochastic rounding of a signed mantissa is implemented, with an int16 exponent
transmitted to avoid clipping or a model-dependent fixed scalar range. Allowed
mantissa widths are 2..16 bits; zero disables quantization. Byte padding and the
two-byte exponent are counted. This is a concrete quantizer adaptation rather
than a reproduction of an unspecified hardware quantizer.

Packet loss affects the uplink only; the downlink is reliable, as required to
keep models synchronized. Late joining/rejoining clients and downlink loss would
require replay/resynchronization and are not implemented. Loss simulation and
uplink/downlink quantization use independent deterministic random streams.

Optional client communication energy coefficients can be supplied:

```bash
python main.py --config configs/pathmnist_iid_zo.yaml --zo_tx_j_per_bit 1e-9 --zo_rx_j_per_bit 5e-10
```

These coefficients are illustrative, not measured device characteristics. The
estimate is `8*(attempted_upload_bytes*tx_coefficient + received_download_bytes*
rx_coefficient)`, including setup reception once. It excludes forward/update
computation, encryption, decryption, server energy, and physical measurements.
No total-energy saving is claimed. Supply both coefficients or neither.

## Communication accounting

Binary application frames are defined in `federated_learning/federated/zo_protocol.py`.
They contain a protocol marker, round/client IDs, sample weight, mode/quantizer
metadata, and the scalar or ciphertext payload. The scalar schema is agreed at
setup, so a full model schema is not repeated every round. Frames validate round
order, roster, context, shape, and lengths; this is not network authentication.

- `client_upload_bytes` counts all serialized upload attempts, including drops.
- `received_upload_bytes` counts frames successfully delivered to the server.
- `server_broadcast_bytes` counts one serialized scalar broadcast.
- `server_download_bytes` counts its unicast equivalent across all `N` clients.
- `communication_setup_bytes` counts one model/settings/public-context distribution
  to all clients, in the first row only. Initial model bytes are obtained from
  actual in-memory serialization, and public-context bytes from SEAL serialization.
- `communication_steady_state_bytes` excludes setup. `communication_volume_bytes`
  includes that round's setup, upload attempts, and unicast-equivalent downloads.
  `communication_cumulative_bytes` accumulates the same convention.

These are serialized application payloads in a simulation, not captured physical
network traffic. TCP/TLS/radio framing, retries, scheduling, and acknowledgements
are excluded. One unquantized plaintext upload is 38 bytes (30-byte header plus
float64); one scalar broadcast is 20 bytes. Quantization adds an exponent and
byte padding, so its requested mantissa width is not the entire frame size.
The existing `scripts.compare_he` upload plot remains compatible: its legacy
float-storage reference is eight bytes per scalar, excluding framing. Use
`client_upload_bytes` for the serialized quantized/encrypted frame totals.

CKKS encrypts one scalar in one ciphertext chunk. Its upload is much larger than
a plaintext float and depends on cryptographic parameters, although its scalar
payload does not grow with the model dimension. Quantization normally does not
reduce the number of CKKS ciphertext chunks. Actual ciphertext serialization
lengths and aggregate ciphertext bytes are recorded, including encryption costs
for dropped uploads. The trusted-decryptor handoff is an in-process role boundary,
not a separately measured network link.

Setup still scales with the model size. Compare cumulative traffic and accuracy
at useful stopping points: fewer bytes per round do not guarantee fewer rounds,
lower total time, better accuracy, or lower total energy. Forward-only probes
still use model replicas, snapshots, and direction storage.

## Cryptographic and wireless scope

This uses the existing **single-key Microsoft SEAL CKKS backend with a trusted
decryptor**. It does not implement xMK-CKKS, per-client secret keys, collaborative
decryption, four-phase OTA transmission, channel-weighted ring arithmetic, or
the privacy paper's honest-but-curious-client security claims. The packet-erasure
simulator is not a physical fading/OTA channel model. The supplied convergence
and security proofs are not asserted for this adapted PathMNIST implementation.

## Code structure and verification

- `config.py` selects the method and validates independent ZO/HE options.
- `federated/server.py` dispatches ZO to `federated/zo_server.py`; its original
  FedAvg branch is preserved.
- `federated/zo_client.py` owns persistent replicas, local queries, and broadcasts.
- `training/zo.py` regenerates directions, evaluates losses, applies scalar
  updates, and provides the centralized ZO reference.
- `federated/zo_protocol.py` owns scalar quantization, frames, and the bridge to
  the existing CKKS encoder, aggregator, and trusted decryptor.

```bash
python -m pytest tests -q
python -m pytest tests -q -o addopts=
```

The second command includes real CKKS tests when the optional dependency is
installed. Tests cover the paper update, scalar-only messages, synchronization,
quantization, dropped/all-lost uploads, constant steady-state plaintext payload
size across model dimensions, setup/energy accounting, actual CNN probes,
plaintext/CKKS agreement, configuration compatibility, and complete synthetic
`main.py` runs. Full PathMNIST accuracy and GPU performance remain to be measured.
