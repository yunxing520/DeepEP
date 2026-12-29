"""CPU contract for EP64, adapted from w4a4_mxfp4_rot_op_golden (1).py.

Use the default H256, UE8M0 block 32 and qmax=None. Stream one owner at
a time to keep the 640-expert reference and its INT8 fold bounded in memory.
"""

import numpy as np
import torch

from .numerics import normalize_clamp
from .reference import make_weights, unpack_weight


CONTRACT = "ep64_prepacked_h256_e2m1_ue8m0_rank_i8_v2"


def fwht_block(x):
    blocks = x.float().reshape(-1, 256)
    for _ in range(8):
        even, odd = blocks[:, 0::2], blocks[:, 1::2]
        blocks = torch.cat((even + odd, even - odd), dim=1)
    return (blocks * 0.0625).bfloat16().reshape_as(x)


def quantize_mxfp4(x):
    """Return packed low-even E2M1 nibbles and biased UE8M0 exponents."""
    blocks = x.bfloat16().reshape(-1, 32)
    peak = blocks.abs().amax(dim=1, keepdim=True).view(torch.int16).int()
    scale = ((peak >> 7) - 2).clamp(0, 254)
    normalized = (blocks.float() / torch.exp2(scale.float() - 127)).clamp(-6, 6)
    mag = normalized.abs()
    # E2M1 grid indices are 0..4 at step 1/2, 4..6 at step 1, then 6..7 at step 2.
    index = torch.where(mag < 2, mag * 2, torch.where(mag < 4, mag + 2, mag / 2 + 4))
    codes = index.round().to(torch.uint8)
    codes |= ((normalized < 0) & (codes != 0)).to(torch.uint8) << 3
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    return packed.reshape(*x.shape[:-1], -1), scale.byte().reshape(*x.shape[:-1], -1)


def rotate_quant_h256(x):
    """Simulate the upstream BF16 producer for CPU fixtures and the FC2 epilogue."""
    return quantize_mxfp4(fwht_block(x.bfloat16()))


def rotate_weight(weight):
    """Offline right rotation of [N,K] weight, using the same basis as activation FWHT."""
    matrix = torch.ones(1, 1)
    for _ in range(8):
        top = torch.cat((matrix, matrix), dim=1)
        bottom = torch.cat((matrix, -matrix), dim=1)
        matrix = torch.cat((top, bottom))
    rotated = weight.float().reshape(-1, 256) @ (matrix / 16)
    return quantize_mxfp4(rotated.reshape_as(weight))


def prepare_projections(raw):
    """Convert the benchmark's original two E640 tensors one expert at a time."""
    for packed, scales in raw:
        e, n, half = packed.shape
        records = torch.empty((e, n, half), dtype=torch.uint8)
        exponents = torch.empty((e, n, half // 16), dtype=torch.uint8)
        for expert in range(e):
            w = torch.from_numpy(unpack_weight((packed[expert], scales[expert])))
            records[expert], exponents[expert] = rotate_weight(w)
        yield records, exponents


def dequantize(pair):
    return torch.from_numpy(unpack_weight(tuple(value.numpy() for value in pair)))


def expert_forward(x_rotated, first, second, clamp=None):
    """Already rotated and dequantized Dispatch rows enter GMM1."""
    projected = (x_rotated @ dequantize(first).T).bfloat16()
    gate, up = projected.float().chunk(2, dim=1)
    limit = normalize_clamp(clamp)
    gate = gate.clamp_max(limit)
    hidden = (gate / (1 + torch.exp(-gate)) * up.clamp(-limit, limit)).bfloat16()
    activation = dequantize(rotate_quant_h256(hidden))
    return (activation @ dequantize(second).T).bfloat16()


def quantize_combine(values):
    scale = values.abs().amax(dim=-1, keepdim=True) / 127.0
    payload = (values / scale.clamp_min(1e-30)).round().clamp(-127, 127).to(torch.int8)
    return payload, scale


def fold_owner(output, ids, weights, first_expert, results):
    """Accumulate one owner's hits in local expert order, then apply exactly one scale per token."""
    active = (ids >= first_expert) & (ids < first_expert + len(results))
    tokens = active.any(dim=1).nonzero().flatten()
    if not tokens.numel():
        return
    partial = output.new_zeros((len(tokens), output.shape[1]))
    local_ids = ids[tokens]
    for expert, rows in enumerate(results):
        if rows is None:
            continue
        token, slot = torch.where(local_ids == first_expert + expert)
        partial.index_add_(0, token, rows.float() * weights[tokens[token], slot, None])
    payload, scale = quantize_combine(partial)
    output[tokens] += payload.float() * scale


def generate(spec, ranks, chunk_tokens):
    from .benchmark import inputs
    from .golden import token_indices

    model, bs, world = spec["model"], spec["bs"], spec["world"]
    local = model["num_experts"] // world
    selected = token_indices(bs, spec["check_tokens"])
    sources = {}
    counts = np.zeros(model["num_experts"], dtype=np.int64)
    config = dict(model=model, seed=spec["seed"])
    for rank in range(world):
        x, ids, weights = inputs(config, rank, bs, spec["routing"], world=world)
        counts += np.bincount(ids.ravel(), minlength=len(counts))
        if rank in ranks:
            sources[rank] = x[selected], ids[selected], weights[selected]
    x, ids, weights = (torch.from_numpy(np.concatenate(arrays)) for arrays in zip(*(sources[r] for r in ranks)))
    del sources
    output = torch.zeros_like(x)
    for part in x.split(chunk_tokens):
        part.copy_(dequantize(rotate_quant_h256(part)))
    for owner in range(world):
        first = owner * local
        if not ((ids >= first) & (ids < first + local)).any():
            continue
        raw = make_weights(local, model["hidden"], model["intermediate_hidden"], spec["seed"] + owner)
        results = []
        for expert in range(local):
            tokens, _ = torch.where(ids == first + expert)
            if len(tokens) == 0:
                results.append(None)
                continue
            projections = [rotate_weight(torch.from_numpy(unpack_weight((w[expert], sf[expert]))))
                           for w, sf in raw]
            results.append(torch.cat([expert_forward(x[index], *projections, spec["activation_clamp"])
                                      for index in tokens.split(chunk_tokens)]))
        fold_owner(output, ids, weights, first, results)
        del raw, results
    values = output.bfloat16().float().numpy().reshape(len(ranks), len(selected), -1)
    return {rank: (values[i], counts[rank * local:(rank + 1) * local], selected)
            for i, rank in enumerate(ranks)}


def check_precision(actual, expected):
    """Apply the supplied INT8 fold thresholds, with an explicit exact-zero case."""
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        return dict(passed=False, cosine=None, snr_db=None)
    a, r = (torch.as_tensor(v, dtype=torch.float32).flatten() for v in (actual, expected))
    norm, error = r.norm().item(), (a - r).norm().item()
    cosine = float(torch.nn.functional.cosine_similarity(a, r, dim=0)) if norm else float(error == 0)
    snr = float(20.0 * np.log10(max(norm, 1e-12) / max(error, 1e-12)))
    return dict(passed=error == 0 or (cosine > 0.999 and snr > 35), cosine=cosine, snr_db=snr)
