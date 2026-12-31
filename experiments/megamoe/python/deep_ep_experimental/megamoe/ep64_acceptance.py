"""Run the 10+1 EP64 case from a torchrun worker using prepared Golden fixtures."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from deep_ep._runtime import _host_boot_id
from deep_ep._store import StoreGroup
from .ep64 import BATCHES, EP64MXFP4, HOSTS, LOCAL, REPLICA_BATCHES, WORLD
from .ep64_golden import projections
from .ep64_routes import LOGICAL
from .mxfp4 import check_precision


def check(group, actual_counts, output, expected, counts, label, directory):
    torch.npu.synchronize()
    actual = output.float().cpu().numpy()
    metrics = check_precision(actual, expected.float().numpy())
    metrics['rank'] = group.rank()
    metrics['counts_equal'] = torch.equal(actual_counts.cpu().long(), counts)
    metrics['passed'] = bool(metrics['passed'] and metrics['counts_equal'])
    reports = group.all_gather(metrics, f'{label} correctness')
    if group.rank() == 0:
        (directory / 'accuracy.json').write_text(json.dumps(reports, indent=2))
        worst = min(reports, key=lambda item: item['snr_db'] or float('-inf'))
        print(f'[ACCURACY] {label} worst={worst}', flush=True)
    if not all(report['passed'] for report in reports):
        raise AssertionError(f'{label} failed full-token validation')


def run(args, group):
    rank = group.rank()
    topology = group.all_gather((_host_boot_id(), int(os.environ['LOCAL_RANK'])), 'EP64 topology')
    hosts = [t[0] for t in topology[::LOCAL]]
    if (len(set(hosts)) != HOSTS or not all(hosts) or group.size() != WORLD
            or any(tuple(t) != (hosts[i // LOCAL], i % LOCAL) for i, t in enumerate(topology))):
        raise ValueError('Expected four hosts with 16 consecutive ranks on each')
    manifest = json.loads((args.fixtures / 'manifest.json').read_text())
    if manifest['slots'] != LOGICAL.tolist():
        raise ValueError('Unexpected expert replica layout')
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    weights = projections(args.fixtures, rank)
    group.barrier('weights ready')
    op = EP64MXFP4(group, weights, redundant_experts=1)
    if rank == 0:
        manifest['host_fold'] = op.host_fold
        manifest['min_fold_batch'] = op.min_fold_batch
        (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    timer = None
    if args.cache_library:
        from .ep64_perf import ReplayTimer
        timer = ReplayTimer(op, group, args.cache_library, args.calls, args.trace)
    for bs in args.bs:
        graph = None
        for routing in args.routing:
            label = f'{routing}_{bs}'
            case = args.fixtures / label
            stats = json.loads((case / 'metrics.json').read_text())
            data = torch.load(case / f'{rank}.pt', weights_only=True)
            if graph is None:
                batch = tuple(t.npu() for t in data[:4])
            else:
                for target, source in zip(batch, data[:4], strict=True):
                    target.copy_(source)
            directory = args.output / label
            if rank == 0:
                directory.mkdir()
                (directory / 'route.json').write_text(json.dumps(stats, indent=2))
            group.barrier(f'{label} ready')
            output = op.forward(*batch)
            actual_counts = op.counts
            if timer:
                if args.trace:
                    op.forward(*batch, trace_buffer=timer.trace[0])
                    actual_counts = timer.trace[-1, :len(op.counts)]
                for _ in range(14):
                    op.forward(*batch)
                torch.npu.synchronize()
                if graph is None:
                    graph, captured_output = timer.capture(batch)
                timer.measure(graph, bs, label, directory, args.replays)
                output = captured_output
            check(group, actual_counts, output, *data[4:], label, directory)
    op.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache-library', type=Path, help='Enable ACL Graph timing with libspot_cache_flush.so')
    parser.add_argument('--calls', type=int, default=53)
    parser.add_argument('--replays', type=int, default=4)
    # Accept earlier launch scripts that explicitly requested the default.
    parser.add_argument('--host-fold', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--trace', action='store_true', help='Record per-core stage cycles on a diagnostic graph')
    parser.add_argument('--bs', type=int, nargs='+', choices=REPLICA_BATCHES, default=BATCHES)
    parser.add_argument('--routing', nargs='+', choices=('p99', 'balanced'), default=['p99', 'balanced'])
    args = parser.parse_args()
    if args.calls <= 3 or args.replays < 1:
        parser.error('At least four calls and one replay are required')
    if args.trace and not args.cache_library:
        parser.error('--trace requires --cache-library')
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    group = StoreGroup.from_env()
    try:
        with torch.npu.stream(torch.npu.Stream()):
            run(args, group)
    except BaseException as exc:
        group.abort(f'{type(exc).__name__}: {exc}')
        raise
    group.close()


if __name__ == '__main__':
    main()
