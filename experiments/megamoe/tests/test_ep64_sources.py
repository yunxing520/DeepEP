"""Exercise the same HostFold tiler and dependency lookups as the device."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from deep_ep_experimental.megamoe.ep64_routes import make_routes


@pytest.fixture(scope="module", params=[(n, 0, 0) for n in range(3, 9)] + [(3, 1, 4), (3, 3, 2), (4, 1, 3)])
def planner(tmp_path_factory, request):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires g++")
    binary = tmp_path_factory.mktemp("source_groups") / "schedule"
    code = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#define DEEPEP_EP64_HOST_FOLD
#define DEEPEP_EP64_REPLICA
#define __gm__
#define __aicore__
using GM_ADDR = uint8_t*;
namespace AscendC { uint64_t GetSystemCycle() { return 0; } }
constexpr uint64_t MEGAMOE_ROCE_WAIT_TIMEOUT_CYCLES = 1;
void trap() { std::abort(); }
template<class T> T asc_load_dev(T* p) { return *p; }
void WriteGmBypassDCache(uint32_t* p, uint32_t v) { *p = v; }
#include "kernels/mega_moe_ep64/wave.hpp"
using namespace MegaMoeImpl::EP64;
alignas(512) static uint8_t memory[ReplicaWorkspaceBytes];

int main(int argc, char**) {
    static_assert(WaveEnd < ReplicaWorkspaceBytes);
    for (uint32_t stripe=0; stripe<Stripes; ++stripe) {
        uint32_t visited = 0;
        for (uint32_t lane=0; lane<Lanes; ++lane) {
            const auto peer = gatewayLane(lane, stripe);
            assert(peer < Lanes && gatewayLane(peer, stripe) == lane);
            visited |= 1U << peer;
        }
        assert(visited == (1U << Lanes) - 1);
    }
    if (argc > 1) {
        for (uint32_t group = 0; group < GroupCount; ++group) {
            for (uint32_t i = 0; i < gatherStripes(group); ++i) {
                const auto part = gatherSlice(group, i);
                if (!part.peer) assert(localGroup(part.stripe) == group);
                std::cout << group << ' ' << part.peer << ' ' << part.stripe << '\n';
            }
        }
        return 0;
    }
    uint32_t epoch = 0, batch;
    while (std::cin >> batch) {
        ++epoch;
        uint32_t hits[GroupCount][Experts];
        for (auto& group : hits) for (auto& n : group) std::cin >> n;
        for (uint32_t w = 0; w < 2; ++w) {
            Wave wave{memory, epoch, w};
            std::vector<int> owner(WaveRows, -1);
            uint32_t row = 0, total = 0, spare = SpareRows;
            std::array<uint32_t, GroupCount> pairs{};
            const uint32_t firstGroup = w ? 2 : 0;
            const uint32_t lastGroup = w ? GroupCount : 2;
            for (uint32_t g = firstGroup; g < lastGroup; ++g) {
                auto* ptr = reinterpret_cast<uint64_t*>(memory + WavePlans + g * 256);
                for (uint32_t e = 0; e < Experts; ++e) {
                    auto prev = g == 1 || g == DownPhases ? wave.span(g-1,e) : SourceSpan{};
                    auto span = placeSpan(row, pairs[g], spare, hits[g][e], g, prev);
                    ptr[e] = span.packed();
                    for (uint32_t i = span.row; i < span.row + span.count; ++i) {
                        assert(i < WaveRows && owner[i] == -1);
                        owner[i] = e;
                    }
                    total += span.count;
                }
                ExpertOrder order;
                for (uint32_t e=0; e<Experts; ++e) order.add(e, hits[g][e]);
                ptr[Experts] = order.packed();
                assert(pairs[g] <= MaxGroupPairs);
                wave.publish(GroupReady,g);
            }
            assert(row <= WaveRows);
            std::vector<uint32_t> first(WaveRows), second(WaveRows);
            std::vector<uint32_t> sectorOwner(WaveRows / SectorRows, InvalidSlot);
            uint32_t notices = 0, count1 = 0, count2 = 0;
            for (uint32_t phase = phaseFor(firstGroup); phase <= phaseFor(lastGroup - 1); ++phase) {
                Wave active{memory, epoch, phase};
                assert(active.bank() == w);
                for (uint32_t core = 0; core < Cubes; ++core) {
                    WaveCursor<true,PairRows> producer{active}, consumer{active};
                    ProjectionJob t, u;
                    for (uint32_t j = core; producer.next(j,t); j += Cubes) {
                        assert(consumer.next(j,u));
                        assert(t.row==u.row && t.count==u.count && t.expert==u.expert && t.col==u.col);
                        assert(j / Cubes < 21 && t.count && t.count<=PairRows && t.row%16==0);
                        for (uint32_t i=t.row; i<t.row+t.count; ++i) {
                            assert(i < WaveRows && owner[i] == int(t.expert));
                            auto bit = 1u << (t.col/Rotation);
                            assert(!(first[i]&bit));
                            first[i] |= bit;
                        }
                        for (auto q : {producer.pair, producer.otherPair}) {
                            if (q==InvalidSlot) continue;
                            assert(phaseFor(q / MaxGroupPairs) == phase ||
                                   (phase+2 == DownPhases && q == producer.otherPair && q / MaxGroupPairs == DownPhases));
                            assert(q % MaxGroupPairs < pairs[q / MaxGroupPairs]);
                            assert(asc_load_dev(reinterpret_cast<uint32_t*>(memory+PairReady+q*Line)) != epoch);
                            wave.publish(PairReady,q);
                            ++notices;
                        }
                        ++count1;
                    }
                }
                for (uint32_t core=0; core<Cubes; ++core) {
                    WaveCursor<false,256> cursor{active};
                    ProjectionJob t;
                    for (uint32_t j=core; cursor.next(j,t); j+=Cubes) {
                        assert(j < ColumnSlots && t.count && t.count<=256 && t.row%SectorRows==0);
                        assert(j % DownColumns == t.col / Rotation);
                        const uint32_t tile = phase * ColumnSlots + j / DownColumns;
                        for (uint32_t i=t.row; i<t.row+t.count; i+=SectorRows) {
                            auto& leader = sectorOwner[i / SectorRows];
                            assert(leader == InvalidSlot || leader == tile);
                            leader = tile;
                        }
                        for (uint32_t i=t.row; i<t.row+t.count; ++i) {
                            assert(i<WaveRows && (owner[i]==-1 || owner[i]==int(t.expert)));
                            auto bit = 1u << (t.col/Rotation);
                            assert(!(second[i]&bit));
                            second[i] |= bit;
                        }
                        ++count2;
                    }
                }
            }
            uint32_t expected = 0;
            for (auto n : pairs) expected += n;
            assert(notices == expected);
            for (uint32_t i=0; i<WaveRows; ++i)
                if (owner[i]>=0) assert(first[i]==63 && second[i]==65535);
            std::cout << total << ' ' << notices << ' ' << count1 << ' ' << count2 << '\n';
        }
        for (uint32_t stripe=0; stripe<Stripes; ++stripe) {
            auto first = stripeBegin(batch, stripe);
            auto length = stripeBegin(batch, stripe+1) - first;
            assert(length && length<=MaxStripeTokens);
            assert(stripeBegin(batch,0)==0 && stripeBegin(batch,Stripes)==batch);
            auto tx=transfer(true,0,3,stripe,batch,length);
            auto rx=transfer(true,3,0,stripe,batch,length);
            assert(tx.src==HostSend+(3*MaxBatch+first)*PacketBytes);
            assert(tx.dst==HostInbox+first*PacketBytes && tx.commit==rx.wait);
            assert(tx.bytes==length*PacketBytes);
            uint32_t cost[MaxStripeTokens+1] = {};
            uint32_t packets[MaxStripeTokens+1] = {};
            for (uint32_t i=0; i<length; ++i) {
                uint32_t n;
                std::cin >> n;
                cost[i+1] = cost[i]+foldCost(n);
                packets[i+1] = packets[i] + (n != 0);
            }
            std::array<bool, ReturnWindows> seen{};
            for (uint32_t reader=0; reader<Vectors/Stripes; ++reader) {
                const auto begin = reader * length / (Vectors/Stripes);
                const auto end = (reader+1) * length / (Vectors/Stripes);
                for (uint32_t t=begin; t<end; ++t)
                    seen.at(t / ReturnRows) = true;
            }
            for (uint32_t start=0; start<length; start+=ReturnRows) {
                const auto window = start / ReturnRows;
                assert(seen.at(window));
                const auto end = std::min(start+ReturnRows, length);
                const auto rows = packets[end] - packets[start];
                const auto send = transfer(true,0,3,stripe,batch,rows,window,packets[start]);
                const auto read = transfer(true,3,0,stripe,batch,0,window);
                assert(send.commit == read.wait && send.commit >= WindowFlags && send.commit < WaveEnd);
                assert(send.commit == tx.commit + window * Hosts * Stripes * Line);
                assert(send.src == tx.src + packets[start] * PacketBytes);
                assert(send.dst == tx.dst + packets[start] * PacketBytes);
                assert(send.bytes == rows * PacketBytes);
                assert(send.dst + send.bytes <= tx.dst + tx.bytes);
            }
            const auto request = transfer(false, 0, 3, stripe, batch, 0);
            assert(request.src == Inputs + first * TokenBytes && request.bytes == length * TokenBytes);
            assert(request.commit == transfer(false, 3, 0, stripe, batch, 0).wait);
            for (uint32_t peer = 0; peer < Hosts; ++peer) {
                const Slice slice{peer, stripe};
                uint32_t workers = 0, mask = 0, planners = 0;
                for (uint32_t group = 0; group < GroupCount; ++group) {
                    for (uint32_t worker = 0; worker < Vectors; ++worker) {
                        const auto task = foldTask(worker, group);
                        if (task.slice.slot() != slice.slot()) continue;
                        const auto owner = peer ? slice.owner() : stripe;
                        if (worker / 2 == owner && worker % 2 == (group != 0)) {
                            if (group == 3) assert(worker / 2 >= FirstOwners);
                            ++planners;
                        }
                        if (oddFoldOnly(group) && worker % 2 == 0) continue;
                        assert(task.workers <= MaxFoldParts && task.part < task.workers);
                        assert(!(mask & (1U << task.part)));
                        if (task.part == 0) assert(worker == 2 * owner + (peer != 0));
                        mask |= 1U << task.part;
                        workers = task.workers;
                    }
                }
                assert(planners == 1 && workers > 0 && mask == (1U << workers) - 1);
                uint32_t start = 0;
                for (uint32_t i = 0; i < workers; ++i) {
                    auto end = splitStripe(cost, length, workers, i + 1);
                    assert(end >= start && end <= length);
                    assert(cost[end]-cost[start] <= (cost[length]+workers-1)/workers+TopK+2);
                    start = end;
                }
                assert(start == length);
                if (peer && stripe >= stripeCut(DownPhases - 2) && stripe < stripeCut(DownPhases - 1)) {
                    assert(workers % 2 == 0);
                    const auto target = (cost[length] * 2 + 1) / 3;
                    start = 0;
                    for (uint32_t part = 1; part <= workers; ++part) {
                        auto stop = splitStripe(cost, length, workers, part, 0, true);
                        assert(start <= stop && stop <= length);
                        if (part == workers / 2)
                            assert(cost[stop] >= target && cost[stop] <= target + TopK + 2);
                        start = stop;
                    }
                    assert(start == length);
                }
                if (peer && stripe < FirstStripes && length >= 2 * ReturnRows) {
                    assert(workers > 1);
                    start = splitStripe(cost, length, workers, 1, ReturnRows);
                    assert(start == ReturnRows);
                    for (uint32_t part = 2; part <= workers; ++part) {
                        auto stop = splitStripe(cost, length, workers, part, ReturnRows);
                        assert(start <= stop && stop <= length);
                        start = stop;
                    }
                    assert(start == length);
                }
            }
        }
    }
}
"""
    waves, first, last = request.param
    flags = [f"-DDEEPEP_EP64_WAVES={waves}"]
    if first:
        flags.extend([f"-DDEEPEP_EP64_FIRST_STRIPES={first}", f"-DDEEPEP_EP64_LAST_STRIPES={last}"])
    subprocess.run([compiler, "-std=c++17", "-O2", *flags,
                    "-I", str(Path(__file__).parents[1] / "csrc"),
                    "-x", "c++", "-", "-o", binary], input=code, text=True, check=True)
    return binary


@pytest.mark.parametrize("bs", [56, 57, 63, 64, 65, 127, 128, 129, 194, 259, 332, 397, 446, 447, 511,
                                *range(448, 513, 8)])
@pytest.mark.parametrize("routing", ["balanced", "p99"])
def test_source_schedule(planner, bs, routing):
    ids, _ = make_routes(bs, routing, 20261201)
    plan = subprocess.check_output([planner, "--segments"], text=True)
    slices = np.fromstring(plan, sep=" ", dtype=int).reshape(-1, 3)
    np.testing.assert_array_equal(np.sort(slices[:, 1] * 8 + slices[:, 2]), np.arange(32))
    # Reconstruct the gateway's (source rank, token, TopK position) mapping
    # in gather order, independently of the FC1/FC2 tiler.
    tokens = [np.arange(s * bs // 8, (s + 1) * bs // 8) for s in range(8)]
    sources = np.arange(64).reshape(4, 16)
    n_groups = int(slices[:, 0].max()) + 1
    counts = np.empty((64, n_groups, 11), dtype=int)
    for host in range(4):
        for group in range(n_groups):
            selected = slices[slices[:, 0] == group]
            rows = np.concatenate([ids[sources[(peer + host) % 4]][:, tokens[stripe]]
                                   for _, peer, stripe in selected], axis=1)
            histogram = np.bincount(rows.ravel(), minlength=704).reshape(64, 11)
            counts[sources[host], group] = histogram[sources[host]]
    expected_counts = np.bincount(ids.ravel(), minlength=704).reshape(64, 11)
    np.testing.assert_array_equal(counts.sum(axis=1), expected_counts)
    records, expected = [], []
    for rank in range(64):
        host, lane = divmod(rank, 16)
        groups = counts[rank]
        stripe_hits = (ids[((host + 1) % 4) * 16 + lane] // 176 == host).sum(axis=1)
        records.append(np.r_[bs, groups.ravel(), stripe_hits])
        expected.extend([groups[:2].sum(), groups[2:].sum()])
    result = subprocess.run([planner], input="\n".join(" ".join(map(str, r)) for r in records),
                            text=True, capture_output=True, timeout=30, check=True)
    actual = np.fromstring(result.stdout, sep=" ", dtype=int).reshape(-1, 4)
    np.testing.assert_array_equal(actual[:, 0], expected)
    assert actual[:, 0].sum() == bs * 64 * 8
    assert (actual[:, 2] <= actual[:, 1]).all()


def test_empty_and_extreme_spans(planner):
    plan = subprocess.check_output([planner, "--segments"], text=True)
    n_groups = int(np.fromstring(plan, sep=" ", dtype=int)[::3].max()) + 1
    rng = np.random.default_rng(12)
    records = []
    for count in [0, 1, 16, 47, 48, 49, 112, 113, 256, 511, 4096]:
        group = np.zeros((n_groups, 11), dtype=int)
        group[[0, 1, 2, -1], 5] = [count, 4096-count, 4096-count, count]
        records.append(np.r_[512, group.ravel(), np.zeros(512, dtype=int)])
    for _ in range(100):
        group = rng.multinomial(7900, rng.dirichlet(np.full(n_groups * 11, .15)))
        records.append(np.r_[512, group, rng.integers(9, size=512)])
    subprocess.run([planner], input="\n".join(" ".join(map(str, r)) for r in records),
                   text=True, capture_output=True, timeout=30, check=True)
