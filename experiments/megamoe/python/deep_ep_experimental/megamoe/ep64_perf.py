"""A5 graph timing using the moe-comm-bench cache and clock helpers."""

import ctypes
import json
import time

import numpy as np
import torch
from moe_comm_bench.cache.icache import ICacheFlusher
from moe_comm_bench.cache.l2 import L2CacheFlusher, L2InputPrefetcher
from moe_comm_bench.clock_align import compute_schedule, estimate_offset, snap_cycles_per_us

from .api import _extension
from .ep64 import WORLD


class ReplayTimer:
    def __init__(self, op, group, library, calls, trace=False):
        self.group = group
        self.op = op
        self.calls = calls
        self.device = op.stats.device
        self.stream = torch.npu.current_stream()
        self.l2 = L2CacheFlusher(str(library), self.device)
        # Use separate vector reads and aclrtMemcpyAsync, even with newer helpers
        # which offer a combined copy kernel.
        self.l2._flush_copy_fn = None
        self.icache = ICacheFlusher(str(library), torch.empty(512, dtype=torch.uint8, device=self.device),
                                   self.l2.aic_count, self.l2.l2_bytes)
        helper = ctypes.CDLL(str(library))
        self.sleep = helper.spot_clock_sleep_until_ptr
        self.sleep.argtypes = [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        self.read = helper.spot_clock_sleep_until
        self.read.argtypes = [ctypes.c_uint64] * 4
        self.targets = torch.zeros(calls, dtype=torch.int64, device=self.device)
        self.releases = torch.zeros((calls, 2), dtype=torch.int64, device=self.device)
        self.ends = torch.zeros_like(self.releases)
        self.samples = torch.zeros((WORLD, 64, 2), dtype=torch.int64, device=self.device)
        self.trace = None
        if trace:
            self.trace_words = 256 if op.host_fold else 128
            self.trace = torch.zeros((calls, 16 + 84 * self.trace_words * 2), dtype=torch.int32, device=self.device)
        self.pass_id = 0
        t0 = self.now()
        wall = time.monotonic_ns()
        time.sleep(.05)
        t1 = self.now()
        self.rate = snap_cycles_per_us((t1 - t0) * 1000 / (time.monotonic_ns() - wall))
        if len(set(group.all_gather(self.rate, 'clock frequency'))) != 1:
            raise RuntimeError('Inconsistent NPU clock rates')

    def now(self):
        if self.read(0, self.ends.data_ptr(), 0, self.stream.npu_stream):
            raise RuntimeError('NPU clock probe failed')
        return int(self.ends[0, 0].item())

    def _clock_models(self):
        rank = self.group.rank()
        self.samples.zero_()
        self.stream.synchronize()
        self.group.barrier('clock calibration')
        _extension()._ep64_clock(self.op.address, self.op.runtime.capacity, self.samples, self.pass_id)
        self.pass_id += 1
        local = self.samples.cpu()
        server = self.group.all_gather(local.tolist() if rank == 0 else None, 'clock replies')[0]
        model = (0, 0)
        if rank:
            rows = [(a, b, c, d) for (a, d), (b, c) in zip(local[rank].tolist(), server[rank], strict=True)]
            model = estimate_offset(rows)
        return self.group.all_gather(model, 'clock offset check')

    def calibrate(self):
        # All ranks see the same invalid set and repeat the entire calibration
        # with a fresh generation before scheduling any timed calls.
        for attempt in range(5):
            models = self._clock_models()
            failed = [i for i, model in enumerate(models) if model is None]
            if not failed:
                self.offset = models[self.group.rank()][0]
                return models
            if self.group.rank() == 0:
                print(f'[CLOCK] Discarded calibration {attempt + 1}, failed ranks {failed}', flush=True)
        raise RuntimeError(f'Failed clock calibration on ranks {failed}')

    def capture(self, batch):
        graph = torch.npu.NPUGraph()
        prefetch = L2InputPrefetcher(zip(('codes', 'scales', 'ids', 'coeff'), batch, strict=True))
        with torch.npu.graph(graph, stream=self.stream):
            for i in range(self.calls):
                self.l2()
                prefetch()
                self.icache()
                if self.sleep(self.targets.data_ptr(), i, self.releases[i].data_ptr(),
                              self.rate * 15_000_000, self.stream.npu_stream):
                    raise RuntimeError('SleepUntilPtr failed')
                trace = None if self.trace is None else self.trace[i]
                output = self.op.forward(*batch, trace_buffer=trace)
                if self.read(0, self.ends[i].data_ptr(), 0, self.stream.npu_stream):
                    raise RuntimeError('Clock read failed')
        return graph, output

    def replay(self, graph, interval_us):
        anchors = self.group.all_gather(self.now(), 'clock anchor')
        targets = np.array(compute_schedule(anchors[0], 200_000, interval_us, self.calls, self.rate))
        self.targets.copy_(torch.from_numpy(targets - self.offset))
        if self.trace is not None:
            # Different routes can use different numbers of compute tiles.
            self.trace.zero_()
        graph.replay()
        self.stream.synchronize()
        entered, released = self.releases.cpu().numpy().T + self.offset
        ends = self.ends[:, 0].cpu().numpy() + self.offset
        valid = (entered < targets) & (released >= targets) & (ends > released)
        durations = np.stack((valid, released - targets, ends - released), axis=1)
        timing = np.asarray(self.group.all_gather(durations.tolist(), 'device release times'))
        if not timing[:, :, 0].all():
            return None
        return dict(rank_max_us=(timing[:, 3:, 2].max(0) / self.rate).tolist(),
                    release_skew_us=(np.ptp(timing[:, :, 1], axis=0) / self.rate).tolist(),
                    rank0_targets=targets.tolist(), interval_us=interval_us)

    def measure(self, graph, bs, label, directory, replays):
        interval = 5000 if bs <= 60 else 10000
        rounds = []
        models = self.calibrate()
        for _ in range(replays + 3):
            report = self.replay(graph, interval)
            if report is None:
                interval *= 2
                continue
            if self.trace is not None:
                path = directory / 'trace' / f'rank_{self.group.rank()}'
                path.mkdir(exist_ok=True, parents=True)
                stamps = self.trace[3:, 16:].contiguous().view(torch.int64).reshape(-1, 84, self.trace_words)
                np.savez_compressed(path / f'{len(rounds)}.npz', cycles=stamps.cpu().numpy(),
                                    release=self.releases[3:, 1].cpu().numpy(), rate=self.rate)
            rounds.append(report)
            if len(rounds) == replays:
                break
        if len(rounds) != replays:
            raise RuntimeError('Failed to meet the common A5 clock deadline')
        durations = np.concatenate([r['rank_max_us'] for r in rounds])
        result = dict(metric='device_release_to_post_kernel_clock_us', calls=self.calls, discarded_per_replay=3,
                      cycles_per_us=self.rate, offset_and_bound_cycles=models, l2_bytes=self.l2.l2_bytes,
                      replay=rounds, mean_us=float(durations.mean()), p50_us=float(np.median(durations)),
                      p99_us=float(np.percentile(durations, 99)), tokens_per_s=WORLD * bs * 1e6 / durations.mean())
        if self.group.rank() == 0:
            filename = 'performance.json' if self.trace is None else 'diagnostics.json'
            (directory / filename).write_text(json.dumps(result, indent=2))
            print(f"[PERF] {label} p50={result['p50_us']:.2f} p99={result['p99_us']:.2f} "
                  f"tokens/s={result['tokens_per_s']:.1f} rate={self.rate} interval={interval}", flush=True)
