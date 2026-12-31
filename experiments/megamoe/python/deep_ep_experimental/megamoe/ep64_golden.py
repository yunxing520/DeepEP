"""Prepare full-token, 64-rank acceptance fixtures with an external PyTorch Golden file."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from . import ep64_routes, reference
from .benchmark import inputs, load_config
from .ep64 import BATCHES, HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, REPLICA_BATCHES, WORLD
from .ep64_routes import LOGICAL, PHYSICAL, SLOTS, make_routes


def load_golden(path):
    spec = importlib.util.spec_from_file_location('w4a4_golden', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def save_tensor(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        torch.save(data, tmp)
    os.replace(tmp.name, path)


def weights(golden, root, seed, owner):
    path = root / f'weights_{owner}.pt'
    if path.exists():
        return
    raw = reference.make_weights(LOCAL_EXPERTS, HIDDEN, INTERMEDIATE, seed + owner)
    projections = []
    for data, scales in raw:
        packed, exponents = [], []
        for w, s in zip(data, scales, strict=True):
            fp32 = torch.from_numpy(reference.unpack_weight((w, s)))
            quant = golden.quantize_mxfp4_weight(fp32.unsqueeze(0), hadamard_size=256)
            packed.append(quant.weight_u8)
            exponents.append(quant.scales_u8)
        projections.append((torch.cat(packed), torch.cat(exponents)))
    save_tensor(path, projections)


def projections(root, rank):
    def read(owner):
        return torch.load(root / f'weights_{owner}.pt', weights_only=True, mmap=True)

    replica_rank, replica_slot = divmod(int(LOGICAL[rank, -1]), LOCAL_EXPERTS)
    result = []
    for primary, replica in zip(read(rank), read(replica_rank), strict=True):
        result.append(tuple(torch.cat((x, y[replica_slot:replica_slot + 1]))
                            for x, y in zip(primary, replica, strict=True)))
    return result


def generate(golden, root, config, bs, routing, workers):
    case = root / f'{routing}_{bs}'
    case.mkdir(exist_ok=True)
    if (case / 'metrics.json').exists():
        return
    routes, stats = make_routes(bs, routing, config['seed'])
    ids = torch.from_numpy(routes)
    samples = [inputs(config, rank, bs, world=WORLD) for rank in range(WORLD)]
    x = torch.from_numpy(np.stack([item[0] for item in samples])).bfloat16()
    coeff = torch.from_numpy(np.stack([item[2] for item in samples]))
    dispatch = golden.ep_dispatch_mxfp4_rot_golden(x, ids, hadamard_size=256, num_experts=PHYSICAL)
    counts = dispatch.expert_counts
    assert counts.shape == (WORLD, SLOTS)
    assert dispatch.comm_stats['remote_dispatch_packets'] == round(stats['remote'] * ids.numel())

    def compute(rank):
        first, second = (golden.MxFp4WeightPack(*p) for p in projections(root, rank))
        gate_up = golden.w4a4_mxfp4_grouped_gemm_from_quantized(
            dispatch.rank_buckets_packed_u8[rank], dispatch.rank_buckets_scales_u8[rank], counts[rank], first)
        gate, up = gate_up.float().chunk(2, dim=1)
        hidden = (gate / (1 + torch.exp(-gate)) * up).bfloat16()
        return golden.w4a4_mxfp4_rot_grouped_gemm_golden(hidden, counts[rank], second, hadamard_size=256)

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(compute, range(WORLD)))
    folded = golden.ep_combine_fold_golden(results, ids, coeff, combine_mode='int8', num_experts=PHYSICAL)
    for rank in range(WORLD):
        tensors = (dispatch.packet_packed_u8, dispatch.packet_scales_u8, ids, coeff, folded.output, counts)
        save_tensor(case / f'{rank}.pt', tuple(t[rank].clone() for t in tensors))
    summary = dict(stats=stats, dispatch=dispatch.comm_stats, combine=folded.comm_stats,
                   route_sha256=hashlib.sha256(routes.tobytes()).hexdigest())
    temp = case / 'metrics.tmp'
    temp.write_text(json.dumps(summary, indent=2))
    temp.replace(case / 'metrics.json')
    print(f'{routing} BS{bs}: {stats}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--golden', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--bs', type=int, nargs='+', choices=REPLICA_BATCHES, default=BATCHES)
    args = parser.parse_args()
    config = load_config('ep64')
    golden = load_golden(args.golden)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    files = [args.golden, Path(__file__), Path(ep64_routes.__file__), Path(reference.__file__),
             Path(inputs.__code__.co_filename)]
    identity = dict(model=config['model'], seed=config['seed'], slots=LOGICAL.tolist(),
                    sources={file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files})
    manifest = root / 'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError('Golden inputs changed. Choose a new output directory.')
    manifest.write_text(json.dumps(identity, indent=2))
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda rank: weights(golden, root, config['seed'], rank), range(WORLD)))
    print('All H256 projection weights ready', flush=True)
    for bs in args.bs:
        for routing in ('p99', 'balanced'):
            generate(golden, root, config, bs, routing, args.workers)


if __name__ == '__main__':
    main()
