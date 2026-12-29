"""CPU checks for four-host, 16-rank-per-host Case 4."""

from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from deep_ep_experimental.megamoe import golden
from deep_ep_experimental.megamoe.benchmark import _global_routes, load_config
from deep_ep_experimental.megamoe.liquid_quant import ACTIVATION_SCALES, calibrated_forward, ep32_metadata, quantize_weights
from deep_ep_experimental.megamoe.packtail import bundle


def unpack_projection(records, metadata):
    """Expand K128 PackTail records once, retaining their physical gate/up order."""
    e, n, width = records.shape
    k = width * 32 // 17
    if (records.dtype != np.uint8 or metadata.dtype != np.uint8 or n % 256 or k % 128
            or width != k // 128 * 68 or metadata.shape != (e, n, k // 64, 2)):
        raise ValueError("Invalid PackTail records or FIX metadata")
    weight = np.empty((e, k, n), dtype=np.int8)
    for expert in range(e):
        tiles = records[expert].reshape(n // 256, k // 128, 17408)
        planes = tiles[..., :16384].reshape(n // 256, k // 128, 2, 256, 32).transpose(0, 3, 1, 2, 4)
        codes = np.stack((planes & 15, planes >> 4), axis=-2).reshape(n, k // 64, 64)
        params = tiles[..., 16384:].reshape(n // 256, k // 128, 2, 256, 2)
        step, offset = params.transpose(2, 0, 3, 1, 4).reshape(2, n, k // 64, 1)
        decoded = codes.astype(np.uint16) * step + offset
        if decoded.max() > 255 or step.min() < 1 or step.max() > 16:
            raise ValueError("Invalid LiquidQuant step or byte overflow")
        weight[expert] = (decoded.astype(np.uint8) ^ 128).view(np.int8).reshape(n, k).T
    # Match the ten-bit multiplier mantissa used by calibrated_forward.
    fix = metadata.reshape(e, -1)[:, -8 * n:].view("<u4")[:, ::2]
    scale = (fix & np.uint32(0xffffe000)).view("<f4")
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Expected positive finite PackTail multipliers")
    return weight, scale


def activate(first, token_scale, clamp):
    """Undo interleaving in each 256-column tile before applying the per-token scale."""
    import torch

    tiles = first.float().reshape(len(first), -1, 2, 128)
    tiles = tiles * (token_scale / ACTIVATION_SCALES[0]).reshape(-1, 1, 1, 1)
    gate, up = tiles.unbind(dim=2)
    gate = gate.clamp_max(clamp)
    up = up.clamp(-clamp, clamp)
    hidden = (gate * torch.sigmoid(gate) * up).to(torch.bfloat16).flatten(1)
    return (hidden.float() / ACTIVATION_SCALES[1]).round().clamp(-128, 127).to(torch.int8)


@pytest.mark.parametrize("bs", [448, 512])
def test_four_host_roundtrip(bs):
    """Reconstruct source prefixes, padded M tiles, gateway slots and four FP32 partials."""
    config = dict(load_config("e640"), liquid=True)
    spec = golden.contract(config, 64, bs, "int8", "ref-balanced", 0)
    assert spec["numerical_contract"] == "liquid_k64_token_int8_v1"
    ids = _global_routes(bs, 64, 640, 8, 0).reshape(64, bs, 8)
    tokens = np.arange(64 * bs).reshape(64, bs)
    weights = np.random.default_rng(42).integers(-9, 10, ids.shape)
    partials = np.zeros((4, 64, bs), np.int64)
    for rank in range(64):
        sources, token, slot = np.nonzero(ids // 10 == rank)
        experts = ids[sources, token, slot] % 10
        histogram = np.bincount(sources * 10 + experts, minlength=640).reshape(64, 10)
        counts = histogram.sum(axis=0)
        np.testing.assert_array_equal(counts, (bs * 8 + 9 - np.arange(10)) // 10)
        prefix = histogram.cumsum(axis=0) - histogram
        row = np.empty(len(experts), np.int64)
        for index, (source, expert) in enumerate(zip(sources, experts)):
            row[index] = expert * 416 + prefix[source, expert]
            prefix[source, expert] += 1
        assert len(np.unique(row)) == bs * 8
        assert np.all(row % 416 < counts[row // 416])
        assert np.all((counts - 208 > 0) & (counts - 208 <= 208))
        route = ((row << 18) | (sources << 12) | (token * 8 + slot)).astype(np.uint32)
        src = (route >> 12) % 64
        gateway = src % 16
        offset = (src // 16) * 4096 + route % 4096
        origin = offset // 4096 * 16 + gateway
        t, j = np.divmod(offset % 4096, 8)
        values = tokens[sources, token] * 641 + rank * 10 + (route >> 18) // 416
        np.add.at(partials[rank // 16], (origin, t), values * weights[origin, t, j])
    expected = ((tokens[:, :, None] * 641 + ids) * weights).sum(axis=2)
    np.testing.assert_array_equal(partials.sum(axis=0), expected)


def test_packtail_expert_matches_integer_oracle():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(17)
    x = rng.integers(-127, 128, (3, 4096), dtype=np.int8)
    scales = np.array([1 / 128, 1 / 256, 1 / 1024], dtype=np.float32)
    projections = []
    reference = []
    for index, (n, k) in enumerate(((3072, 4096), (4096, 1536))):
        w = quantize_weights(rng.standard_normal((n, k), dtype=np.float32) * 0.02)
        reference.append(w)
        meta = ep32_metadata(w, ACTIVATION_SCALES[index])
        projection = bundle(w.packed[None], meta[None], index == 0)
        weight, scale = unpack_projection(*projection)
        projections.append((torch.from_numpy(weight[0]).int(), torch.from_numpy(scale[0])))

    def project(rows, index):
        weight, scale = projections[index]
        return ((rows.int() @ weight).float() * scale).bfloat16()

    first = project(torch.from_numpy(x), 0)
    hidden = activate(first, torch.from_numpy(scales), 1.0)
    actual = project(hidden, 1).float().numpy()
    expected = calibrated_forward(x, *reference, clamp=1.0, token_scale=scales)
    np.testing.assert_array_equal(actual, expected)


def test_ep64_rejects_invalid_geometry():
    config = dict(load_config("e640"), liquid=True)
    config["model"]["num_experts"] = 320
    with pytest.raises(ValueError, match="E640"):
        golden.contract(config, 64, 448, "int8", "ref-balanced", 0)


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
    for (uint32_t batch : {448U, 512U}) {
        assert(batch * RouteBytes <= MetadataStride);
        assert((batch * RouteBytes) % 32 == 0);
        for (uint32_t host = 0; host < Hosts; ++host) {
            std::set<uint32_t> flags, writes;
            for (bool returning : {false, true}) {
                const auto stride = returning ? PartialBytes : InputBytes;
                const auto size = batch * (returning ? H * sizeof(float) : TokenBytes);
                for (uint32_t peer = 0; peer < Hosts; ++peer) {
                    if (host == peer) continue;
                    uint32_t covered = 0;
                    for (uint32_t stripe = 0; stripe < Stripes; ++stripe) {
                        auto tx = transfer(returning, host, peer, stripe, batch);
                        auto rx = transfer(returning, peer, host, stripe, batch);
                        assert(tx.commit == rx.wait && tx.wait == rx.commit);
                        assert(tx.wait >= NetworkFlags && tx.wait < LocalFlags && tx.wait % Line == 0);
                        assert(flags.insert(tx.wait).second);
                        assert(tx.bytes == rx.bytes && tx.bytes % Line == 0);
                        assert(tx.src == (returning ? Partials + peer * stride : Inputs + host * stride) + covered);
                        assert(rx.dst == (returning ? Inbox : Inputs) + peer * stride + covered);
                        assert(writes.insert(rx.dst).second);
                        covered += tx.bytes;
                    }
                    assert(covered >= size && covered <= stride);
                }
            }
            assert(flags.size() == 2 * (Hosts - 1) * Stripes);
        }
    }
}
"""
    binary = tmp_path / "ep64"
    subprocess.run([compiler, "-std=c++17", "-I", str(Path(__file__).parents[1] / "csrc"),
                    "-x", "c++", "-", "-o", binary], input=source, text=True, check=True)
    subprocess.run([binary], check=True)
