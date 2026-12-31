"""CPU checks for four-host, 16-rank-per-host Case 4."""

from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from deep_ep_experimental.megamoe import golden
from deep_ep_experimental.megamoe.benchmark import _global_routes, load_config
from deep_ep_experimental.megamoe.ep64 import BATCHES, SWEEP_BATCHES
from deep_ep_experimental.megamoe.ep64_routes import LOGICAL, P99_LIMITS, SLOTS, make_routes


@pytest.mark.parametrize("bs", sorted(set(BATCHES) | set(SWEEP_BATCHES)))
@pytest.mark.parametrize("routing", ["balanced", "p99"])
def test_ep64_replica_routes(bs, routing):
    routes, stats = make_routes(bs, routing, load_config("ep64")["seed"])
    assert routes.shape == (64, bs, 8)
    np.testing.assert_array_equal(LOGICAL[:, :10].ravel(), np.arange(640))
    np.testing.assert_array_equal(LOGICAL[:, 10], np.roll(LOGICAL[:, 0], -1))
    assert np.all(np.diff(np.sort(LOGICAL.ravel()[routes], axis=2), axis=2) > 0)
    counts = np.bincount(routes.ravel(), minlength=64 * SLOTS).reshape(64, SLOTS)
    if bs > 1 or routing == "p99":
        assert counts[:, -1].sum() > 0
    assert ((counts + 15) // 16 * 16).sum(axis=1).max() <= 8192
    if routing == "balanced":
        assert np.all(counts.sum(axis=1) == bs * 8)
        assert np.ptp(counts) <= 1
    else:
        for key, (low, high) in P99_LIMITS.items():
            if bs == 1 and key == "busiest_top":
                assert stats[key] == 13 / 14
            else:
                assert low <= stats[key] <= high
        owners = routes // SLOTS
        packets = np.zeros((64, 64 * bs), dtype=bool)
        packets[owners.reshape(-1, 8), np.arange(64 * bs)[:, None]] = True
        source = np.arange(64).repeat(bs)
        dest = np.arange(64)[:, None]
        assert stats["remote"] == (packets & (source != dest)).sum() / routes.size
        received = packets & (source // 16 != dest // 16)
        assert stats["cross_group"] == received.reshape(4, -1).sum(1).max() / routes.size


@pytest.mark.parametrize("bs", BATCHES)
def test_four_host_roundtrip(bs):
    """Check the rank quotas and independently reconstruct each compressed return stripe."""
    config = dict(load_config("ep64"), mxfp4=True)
    assert tuple(config["bs_values"]) == BATCHES
    spec = golden.contract(config, 64, bs, "mxfp4", "ref-balanced", 0)
    assert spec["numerical_contract"] == "ep64_prepacked_h256_e2m1_ue8m0_rank_i8_v2"
    ids = _global_routes(bs, 64, 640, 8, 0).reshape(64, bs, 8)
    quotas = (bs * 8 + 9 - np.arange(10)) // 10
    np.testing.assert_array_equal(np.bincount(ids.ravel()), np.tile(quotas, 64))
    group = (bs + 7) // 8
    for src in range(64):
        owners = ids[src] // 10
        for start in range(0, bs, group):
            stripe = owners[start:start + group]
            packets = [stripe[stripe // 16 == host] for host in range(4)]
            cursor = [0] * 4
            for ranks in stripe:
                gather = []
                for rank in ranks:
                    host = rank // 16
                    slot = start * 8 + cursor[host]
                    gather.append((int(rank) << 12) | slot)
                    cursor[host] += 1
                received = [packets[key >> 16][(key & 4095) - start * 8] for key in sorted(gather)]
                np.testing.assert_array_equal(received, np.sort(ranks))
            assert cursor == list(map(len, packets))


def test_ep64_dispatch_passes_through_prepacked_input(monkeypatch):
    torch = pytest.importorskip("torch")
    from deep_ep_experimental.megamoe.ep64 import EP64MXFP4

    stream = object()
    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        current_stream=lambda: stream, is_current_stream_capturing=lambda: False), raising=False)
    calls = []
    op = EP64MXFP4.__new__(EP64MXFP4)
    op.runtime = SimpleNamespace(ensure_alive=lambda: None, capacity=208 << 20)
    op.address, op.stream, op.epoch, op.clamp = 512, stream, 0, 20.0
    op.host_fold = False
    op.batches = BATCHES
    op.projections = [object() for _ in range(4)]
    op.stats = torch.empty(16, dtype=torch.int32)
    op.launch = lambda *args: calls.append(args)
    codes = torch.randint(256, (4, 2048), dtype=torch.uint8)
    scales = torch.randint(128, (4, 128), dtype=torch.uint8)
    ids = torch.zeros((4, 8), dtype=torch.int32)
    coeff = torch.ones((4, 8))
    result = op.forward(codes, scales, ids, coeff)
    assert result.dtype == torch.bfloat16 and result.shape == (4, 4096)
    assert len(calls) == op.epoch == 1
    expected = (codes, scales, ids, coeff, *op.projections, result, op.stats)
    assert calls[0][-1] is False
    assert all(a is b for a, b in zip(calls[0][-2], expected, strict=True))
    for x, sf in ((codes.bfloat16(), scales), (codes, scales[:, :64]), (codes, scales.float())):
        with pytest.raises(ValueError, match="E2M1"):
            op.forward(x, sf, ids, coeff)
    assert len(calls) == op.epoch == 1
    with pytest.raises(ValueError, match="input mxfp4"):
        golden.contract(dict(load_config("ep64"), mxfp4=True), 64, 4, "bf16", "ref-balanced", 0)


def test_fwht_e2m1_rounding_and_zero():
    torch = pytest.importorskip("torch")
    from deep_ep_experimental.megamoe import mxfp4

    x = torch.zeros(2, 256)
    x[0, 0] = 16
    rotated = mxfp4.fwht_block(x)
    assert torch.all(rotated[0] == 1) and torch.all(rotated[1] == 0)
    x[0, :10] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6, -0.25, -6])
    packed, scales = mxfp4.quantize_mxfp4(x)
    assert scales[0, 0] == 127 and torch.all(scales[1] == 0)
    assert packed[0, :5].tolist() == [0x20, 0x42, 0x64, 0x76, 0xF0]
    assert torch.all(packed[1] == 0)


def test_weighted_rank_fold_before_quantization():
    torch = pytest.importorskip("torch")
    from deep_ep_experimental.megamoe import mxfp4

    ids = torch.tensor([[2, 1, 0], [0, 1, 2]])
    coeff = torch.tensor([[1., -0.5, 2.], [0., 0., 0.]])
    out = torch.zeros(2, 4)
    first = torch.tensor([[1., 2., 3., 1.]] * 2).bfloat16()
    second = torch.tensor([[1., 4., -1., 2.]] * 2).bfloat16()
    mxfp4.fold_owner(out, ids, coeff, 0, [first, second])
    partial = 2 * first[0].float() - 0.5 * second[0].float()
    scale = partial.abs().max() / 127
    assert torch.equal(out[0], (partial / scale).round() * scale)
    assert torch.all(out[1] == 0)
    q, sf = mxfp4.quantize_combine(out[1:])
    assert not q.any() and sf.item() == 0


def test_ep64_rejects_invalid_geometry():
    config = dict(load_config("ep64"), mxfp4=True)
    config["model"]["num_experts"] = 320
    with pytest.raises(ValueError, match="E640"):
        golden.contract(config, 64, 448, "mxfp4", "ref-balanced", 0)


def test_urma_routes_and_roce_stripes(tmp_path):
    """Check the production address arithmetic for every gateway pair, QP and phase."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires g++")
    source = r"""
#include <cassert>
#include <set>
#include "kernels/mega_moe_ep64/layout.hpp"

int main() {
    using namespace MegaMoeImpl::EP64;
    for (uint32_t rank = 0; rank < World; ++rank) {
        std::set<uint32_t> owners, flags, metadata;
        for (uint32_t worker = 0; worker < Vectors; ++worker) {
            for (uint32_t s = worker; s < World; s += Vectors) {
                const auto tx = localRoute(rank, s);
                assert(tx.peer / Lanes == rank / Lanes && tx.peer % Lanes == s % Lanes);
                assert(tx.qp == s / Lanes && tx.qp < Hosts);
                assert(tx.input == Inputs + tx.qp * InputBytes);
                assert(tx.metadata >= Metadata && tx.metadata + MetadataStride <= WorkspaceBytes);
                assert((tx.metadata - Metadata) % MetadataStride == 0 && metadata.insert(tx.metadata).second);
                if (tx.peer == rank) continue;
                // The QP0 signal writer in publishInputs must also own its data queue.
                if (tx.qp == 0) assert(worker == tx.peer % Lanes);
                assert(owners.insert(tx.peer * Hosts + tx.qp).second);
                const auto rx = localRoute(tx.peer, tx.qp * Lanes + rank % Lanes);
                assert(rx.peer == rank && rx.qp == tx.qp);
                assert(rx.commit == tx.wait && rx.wait == tx.commit);
                assert(tx.wait >= ReturnFlags && tx.wait < Histogram && tx.wait % Line == 0);
                assert(flags.insert(tx.wait).second);
            }
        }
        assert(owners.size() == (Lanes - 1) * Hosts && flags.size() == owners.size());
        assert(metadata.size() == World);
    }
    for (uint32_t batch : {4U, 10U, 60U, 448U, 512U}) {
        for (uint32_t workers : {CodeWorkers, ScaleWorkers}) {
            const auto bytes = batch * (workers == CodeWorkers ? CodeBytes : ScaleBytes);
            uint32_t offset = 0;
            for (uint32_t w = 0; w < workers; ++w) {
                const auto part = inputSlice(bytes, w, workers);
                assert(part.offset == offset && part.bytes && part.bytes % 32 == 0);
                offset += part.bytes;
            }
            assert(offset == bytes);
        }
        for (bool first : {true, false}) {
            const auto jobs = projectionJobs(first, batch);
            std::set<uint32_t> tiles;
            uint32_t next[Vectors] = {};
            for (uint32_t w = 0; w < Vectors; ++w) next[w] = w / 2 + (w % 2) * Cubes;
            for (uint32_t c = 0; c < Cubes; ++c) {
                for (uint32_t j = c; j < jobs; j += Cubes) {
                    auto block = projectionJob(first, batch, j);
                    assert(block.expert == block.row / Pitch && block.expert < Experts);
                    assert(block.row % 16 == 0 && block.count > 0);
                    assert(block.count <= (first ? PairRows : 256));
                    if (first) {
                        const uint32_t w = 2 * c + (j / Cubes) % 2;
                        assert(next[w] == j);
                        next[w] += Vectors;
                    }
                    for (uint32_t r = block.row; r < block.row + block.count; ++r) {
                        assert(r % Pitch < rowsFor(batch, block.expert));
                        assert(block.col % Rotation == 0 && block.col < (first ? I : H));
                        assert(tiles.insert(r * H + block.col).second);
                    }
                }
            }
            if (first) for (auto j : next) assert(j >= jobs);
            assert(tiles.size() == batch * TopK * (first ? I : H) / Rotation);
        }
        assert(batch * RouteBytes <= MetadataStride);
        assert((batch * RouteBytes) % 32 == 0);
        for (uint32_t host = 0; host < Hosts; ++host) {
            std::set<uint32_t> flags, writes;
            for (bool returning : {false, true}) {
                const auto stride = returning ? PartialBytes : InputBytes;
                const auto size = batch * (returning ? TopK * PacketBytes : TokenBytes);
                for (uint32_t peer = 0; peer < Hosts; ++peer) {
                    if (host == peer) continue;
                    uint32_t covered = 0;
                    for (uint32_t stripe = 0; stripe < Stripes; ++stripe) {
                        const auto start = stripe * stripeTokens(batch);
                        if (returning && start >= batch) break;
                        const auto packets = returning ? std::min(batch - start, stripeTokens(batch)) * TopK : 0;
                        auto tx = transfer(returning, host, peer, stripe, batch, packets);
                        auto rx = transfer(returning, peer, host, stripe, batch, packets);
                        if (returning) {
                            const auto empty = transfer(true, host, peer, stripe, batch, 0);
                            assert(empty.bytes == 0 && empty.commit == tx.commit);
                        }
                        assert(tx.commit == rx.wait && tx.wait == rx.commit);
                        assert(tx.wait >= NetworkFlags && tx.wait < LocalFlags && tx.wait % Line == 0);
                        assert(flags.insert(tx.wait).second);
                        assert(tx.bytes == rx.bytes && tx.bytes % (returning ? 64 : Line) == 0);
                        assert(tx.src == (returning ? Returned + peer * stride : Inputs + host * stride) + covered);
                        assert(rx.dst == (returning ? Inbox : Inputs) + peer * stride + covered);
                        assert(writes.insert(rx.dst).second);
                        covered += tx.bytes;
                    }
                    assert(covered >= size && covered <= stride);
                }
            }
            const auto active = (batch + stripeTokens(batch) - 1) / stripeTokens(batch);
            assert(flags.size() == (Hosts - 1) * (Stripes + active));
        }
    }
}
"""
    binary = tmp_path / "ep64"
    subprocess.run([compiler, "-std=c++17", "-I", str(Path(__file__).parents[1] / "csrc"),
                    "-x", "c++", "-", "-o", binary], input=source, text=True, check=True)
    subprocess.run([binary], check=True)
