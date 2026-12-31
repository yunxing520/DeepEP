#pragma once

#include "layout.hpp"
#include "kernels/mega_moe_ep32/common/mega_moe_roce.hpp"

namespace MegaMoeImpl::EP64 {
using namespace AscendC;

// Trace rows follow the 16 int32 count entries in a separate diagnostic launch.
// No global stores, clock reads or extra barriers in the timing binary.
#ifdef DEEPEP_EP64_CORE_TRACE
constexpr uint32_t TraceWords = DEEPEP_EP64_CORE_TRACE;
#else
constexpr uint32_t TraceWords = 24;
#endif

// Seventeen FC1 tile triples fit before the packet counters. With M112
// a highly skewed wave can need one more. FC2 uses at most slots 100..123.
constexpr uint32_t MaxFirstTiles = (Rows / PairRows + Experts) * PairColumns;
constexpr uint32_t MaxSecondTiles = (Rows / 256 + Experts - 1) * (H / Rotation);
static_assert(MaxFirstTiles <= 18 * Cubes && MaxSecondTiles <= 24 * Cubes);

__aicore__ inline uint32_t pairTraceSlot(uint32_t tile)
{
    if constexpr (HostFold) return 32 + 3 * tile;
    return tile < 17 ? 48 + 3 * tile : 125;
}

struct StageTrace {
    __gm__ uint64_t* row;
    // A full trace has a 16-word launch/retirement header, followed
    // by 30 independent timestamps or counters per compute wave.
    __aicore__ inline void waveEvent(uint32_t wave, uint32_t field) const
    {
        if constexpr (HostFold && TraceWords == 256) event(16 + 30 * wave + field);
    }

    __aicore__ inline void waveValue(uint32_t wave, uint32_t field, uint64_t value) const
    {
        if constexpr (HostFold && TraceWords == 256) counter(16 + 30 * wave + field, value);
    }

    __aicore__ inline void foldEvent(uint32_t group, uint32_t field) const
    {
        if (group) waveEvent(group - 1, 12 + field);
        else if constexpr (TraceWords == 256) event(12 + field);
    }

    __aicore__ inline void tileEvent(uint32_t slot) const
    {
        if constexpr (!HostFold) event(slot);
    }

    __aicore__ inline void mark(uint32_t index) const
    {
#ifdef DEEPEP_EP64_TRACE
        WriteGmBypassDCache(row + index, static_cast<uint64_t>(GetSystemCycle()));
#endif
    }

    __aicore__ inline void event(uint32_t index) const
    {
#ifdef DEEPEP_EP64_CORE_TRACE
        mark(index);
#endif
    }

    __aicore__ inline void counter(uint32_t index, uint64_t value) const
    {
#ifdef DEEPEP_EP64_TRACE
        WriteGmBypassDCache(row + index, value);
#endif
    }
};

#ifdef __DAV_C310_VEC__
static_assert(ACLSHMEM_UDMA_SUPPORTED && !ACLSHMEM_RELAY_SUPPORTED,
              "EP64 requires direct-mode Ascend 950 UDMA");
template<class T>
__aicore__ inline GlobalTensor<T> gm(GM_ADDR ptr)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr));
    return tensor;
}

template<class T>
__aicore__ inline LocalTensor<T> ub(uint32_t offset, uint32_t count)
{
    return LocalTensor<T>(TPosition::VECCALC, offset, count);
}

template<HardEvent Event>
__aicore__ inline void fence()
{
    SetFlag<Event>(6);
    WaitFlag<Event>(6);
}

// Synchronous DMA, used only with complete 32-byte blocks. The caller can
// immediately reuse the staging area, including for a different pipe.
__aicore__ inline void copy(GM_ADDR dst, GM_ADDR src, uint32_t bytes)
{
    auto tmp = ub<uint8_t>(0, bytes);
    DataCopy(tmp, gm<uint8_t>(src), bytes);
    fence<HardEvent::MTE2_MTE3>();
    DataCopy(gm<uint8_t>(dst), tmp, bytes);
    fence<HardEvent::MTE3_MTE2>();
}

struct Gateway {
    GM_ADDR base;
    uint32_t rank, batch, epoch, worker;
    StageTrace trace;

    __aicore__ inline uint32_t host() const { return rank / Lanes; }
    __aicore__ inline uint32_t lane() const { return rank % Lanes; }

    __aicore__ inline uint32_t gatewayRank(uint32_t remote, uint32_t stripe) const
    {
        return remote * Lanes + gatewayLane(lane(), stripe);
    }

    __aicore__ inline GM_ADDR peerBase(uint32_t peer) const
    {
        if (peer == rank) return base;
        return reinterpret_cast<GM_ADDR>(aclshmem_ptr(base, peer));
    }

    // Both addresses use the caller's symmetric base. The SDK translates the
    // GET source or PUT destination. Self transfers stay on this card.
    __aicore__ inline void fetch(LocalRoute route, uint32_t dst, uint32_t src, uint32_t bytes) const
    {
        if (route.peer == rank) {
            copy(base + dst, base + src, bytes);
            return;
        }
        aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S, ACLSHMEMX_UDMA_OP_CONFIG_RO>(
            base + dst, base + src, nullptr, bytes, route.peer, route.qp);
    }

    __aicore__ inline void drain(LocalRoute route) const
    {
        if (route.peer != rank) aclshmemx_udma_qp_quiet(route.peer, route.qp);
    }

    __aicore__ inline void returnRow(LocalRoute route, uint32_t dst, uint32_t src) const
    {
        if (route.peer == rank) {
            copy(base + dst, base + src, PacketBytes);
            return;
        }
        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S, ACLSHMEMX_UDMA_OP_CONFIG_RO>(
            base + dst, base + src, nullptr, PacketBytes, route.peer, route.qp);
    }

    __aicore__ inline void signal(LocalRoute route, uint32_t offset) const
    {
        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
            base + offset, base + Sequence, nullptr, 32, route.peer, route.qp);
        drain(route);
    }

    // One AIV owns each stripe's (peer, QP) through PUT, commit and CQ drain.
    template<bool Return>
    __aicore__ inline void exchange(uint32_t packets = 0, uint32_t window = 0, uint32_t packetStart = 0) const
    {
        const uint32_t remote = worker / Stripes;
        if (remote >= Hosts || remote == host()) return;
        const uint32_t stripe = worker % Stripes, peer = gatewayRank(remote, stripe);
        if (stripe >= activeStripes(batch)) return;
        if (Return && stripe * stripeTokens(batch) >= batch) return;

        const auto packet = transfer(Return, host(), remote, stripe, batch, packets, window, packetStart);
        auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(1024);
        const uint32_t qp = HostFold && !Return ? stripe % InputQueues + 1 : stripe + 1;
        RocePutBytes(base + packet.dst, base + packet.src, packet.bytes, peer, scratch, qp);
        RocePublishCommit(base + packet.commit, base + Sequence, peer, scratch, qp);
        if constexpr (!Replica) RoceFinishOutstanding(peer, scratch, stripe + 1);
        if constexpr (HostFold) return;
        trace.event(Return ? 33 : 25);
        if constexpr (Replica && !Return) return;
        RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + packet.wait),
                       epoch, peer, scratch, stripe + 1);
    }

    // A received commit is sufficient for consumers. Retire both outbound
    // phases on their original QP owner before the next invocation can reuse
    // the input, return and sequence buffers.
    __aicore__ inline void retire() const
    {
        const uint32_t remote = worker / Stripes, stripe = worker % Stripes;
        if (remote >= Hosts || remote == host() || stripe >= activeStripes(batch)) return;
        auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(1024);
        RoceFinishOutstanding(gatewayRank(remote, stripe), scratch, stripe + 1);
    }

    // Each direct-path source has its own UDMA queue. Its owner can
    // publish readiness while unrelated host inputs are still in flight.
    __aicore__ inline void publishInputs() const
    {
        if constexpr (Replica) {
            for (uint32_t source = worker; source < World; source += Vectors) {
                const auto route = localRoute(rank, source);
                if (route.qp != host()) {
                    for (uint32_t stripe = 0; stripe < activeStripes(batch); ++stripe) {
                        const auto input = transfer(false, host(), route.qp, stripe, batch, 0);
                        RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + input.wait),
                                       epoch, route.qp * Lanes + lane());
                    }
                }
                if (route.peer != rank) signal(route, SourceReady + (route.commit - ReturnFlags));
            }
            trace.event(26);
            trace.event(28);
            return;
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        trace.event(26);
        if (worker < Lanes && worker != lane()) {
            const auto route = localRoute(rank, worker);
            signal(route, LocalFlags + lane() * Line);
            trace.event(27);
            RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + LocalFlags + worker * Line),
                           epoch, route.peer);
        }
        trace.event(28);
        SyncAll<true>();
    }

    // The same worker posts all rows and the SO commit on each QP. Empty
    // routes also signal. Post both sources before waiting on either peer.
    __aicore__ inline void finishReturns() const
    {
        for (uint32_t source = worker; source < World; source += Vectors) {
            const auto route = localRoute(rank, source);
            if (route.peer != rank) signal(route, route.commit);
            else if constexpr (Replica) {
                fence<HardEvent::MTE3_S>();
                WriteGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(base + route.commit), epoch);
            }
        }
        trace.event(31);
        if constexpr (Replica) {
            // Each QP needs only the local contributions for its source
            // host. Other gateway groups can keep filling their buffers.
            const uint32_t source = worker / Stripes, stripe = worker % Stripes;
            if (source < Hosts && stripe < activeStripes(batch) && stripe * stripeTokens(batch) < batch) {
                for (uint32_t i = 0; i < Lanes; ++i) {
                    const auto route = localRoute(rank, source * Lanes + i);
                    RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + route.wait), epoch, route.peer);
                }
                if (source == host())
                    WriteGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(base + PlanReady + stripe * Line), epoch);
            }
            trace.event(32);
            return;
        }
        for (uint32_t source = worker; source < World; source += Vectors) {
            const auto route = localRoute(rank, source);
            if (route.peer != rank)
                RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + route.wait), epoch, route.peer);
        }
        trace.event(32);
        SyncAll<true>();
    }

    // Assign return slots once at the source, in the same first-hit order as
    // planReturns. The record keeps the physical ID in the low 16 bits.
    __aicore__ inline void publishRoutes(GM_ADDR ids, GM_ADDR meta) const
    {
        const uint32_t first = worker * stripeTokens(batch);
        if (first >= batch) return;
        const uint32_t length = stripeTokens(batch) < batch - first ? stripeTokens(batch) : batch - first;
        auto records = ub<uint32_t>(32768, length * TopK);
        DataCopy(records, gm<uint32_t>(ids + first * TopK * 4), length * TopK);
        fence<HardEvent::MTE2_S>();
        uint32_t filled[Hosts] = {};
        auto slots = ub<uint32_t>(40960, World);
        for (uint32_t t = 0; t < length; ++t) {
            uint64_t seen = 0;
            for (uint32_t k = 0; k < TopK; ++k) {
                const auto j = t * TopK + k;
                const auto id = records.GetValue(j);
                if (id >= World * Experts) trap();
                const auto owner = id / Experts;
                const uint64_t bit = 1ULL << owner;
                if (!(seen & bit)) {
                    seen |= bit;
                    slots.SetValue(owner, first * TopK + filled[owner / Lanes]++);
                }
                records.SetValue(j, id | (slots.GetValue(owner) << 16));
            }
        }
        fence<HardEvent::S_MTE3>();
        DataCopy(gm<uint32_t>(meta + first * TopK * 4), records, length * TopK);
    }

    __aicore__ inline void publishEpoch() const
    {
        auto seq = ub<uint32_t>(0, 8);
        seq.SetValue(0, epoch);
        fence<HardEvent::S_MTE3>();
        DataCopy(gm<uint32_t>(base + Sequence), seq, 8);
        fence<HardEvent::MTE3_S>();
    }

    __aicore__ inline void packRows(GM_ADDR dst, GM_ADDR x, GM_ADDR xScale, uint32_t first, uint32_t rows) const
    {
        auto tmp = ub<uint8_t>(0, rows * PayloadBytes);
        DataCopy(tmp, gm<uint8_t>(x + first * CodeBytes),
                 DataCopyParams{static_cast<uint16_t>(rows), CodeBytes / 32, 0, ScaleBytes / 32});
        DataCopy(tmp[CodeBytes], gm<uint8_t>(xScale + first * ScaleBytes),
                 DataCopyParams{static_cast<uint16_t>(rows), ScaleBytes / 32, 0, CodeBytes / 32});
        fence<HardEvent::MTE2_MTE3>();
        DataCopy(gm<uint8_t>(dst), tmp, rows * PayloadBytes);
        fence<HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void publish(GM_ADDR x, GM_ADDR xScale, GM_ADDR ids, GM_ADDR weights) const
    {
        auto* packet = base + Inputs + host() * InputBytes;
        auto* scales = packet + batch * CodeBytes;
        auto* meta = scales + batch * ScaleBytes;
        constexpr uint32_t metadataWorker = CodeWorkers + ScaleWorkers;
        if constexpr (HostFold) {
            if (worker == metadataWorker + 2) {
                publishEpoch();
                fence<HardEvent::S_MTE2>();
            }
            // Six packers per QP, plus one for its ID and weight arrays.
            constexpr uint32_t packers = Vectors / Stripes - 1;
            const uint32_t stripe = worker % Stripes, part = worker / Stripes;
            const uint32_t width = stripeWidth(batch, stripe);
            const uint32_t token = stripeBegin(batch, stripe);
            auto* slice = packet + token * TokenBytes;
            if (part == packers) {
                copy(slice, ids + token * TopK * 4, width * TopK * 4);
                copy(slice + width * TopK * 4, weights + token * TopK * 4, width * TopK * 4);
            } else {
                const uint32_t offset = width * part / packers;
                const uint32_t rows = width * (part + 1) / packers - offset;
                packRows(slice + width * RouteBytes + offset * PayloadBytes, x, xScale, token + offset, rows);
            }
        } else if (Replica && worker < metadataWorker) {
            // Pack one token's codes and exponents into a single GET. The
            // columns remain K-contiguous for the two CATLASS input layouts.
            const uint32_t first = batch * worker / metadataWorker;
            const uint32_t rows = batch * (worker + 1) / metadataWorker - first;
            if (rows) packRows(packet + first * PayloadBytes, x, xScale, first, rows);
        } else if (worker < CodeWorkers) {
            const auto part = inputSlice(batch * CodeBytes, worker, CodeWorkers);
            copy(packet + part.offset, x + part.offset, part.bytes);
        } else if (worker < metadataWorker) {
            const auto part = inputSlice(batch * ScaleBytes, worker - CodeWorkers, ScaleWorkers);
            copy(scales + part.offset, xScale + part.offset, part.bytes);
        } else if (worker == metadataWorker && (HostFold || !Replica)) {
            copy(meta, ids, batch * TopK * sizeof(uint32_t));
        } else if (worker == metadataWorker + 1) {
            copy(meta + batch * TopK * sizeof(uint32_t), weights, batch * TopK * sizeof(float));
        } else if (!HostFold && worker == metadataWorker + 2) {
            publishEpoch();
        }
        if constexpr (HostFold) {
            // The metadata packer commits one stripe as soon as its six
            // data producers finish. Other QPs advance independently.
            fence<HardEvent::MTE3_S>();
            if (worker >= MetadataPackers) {
                for (uint32_t i = worker % Stripes; i < MetadataPackers; i += Stripes)
                    RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + PackReady + i * Line), epoch, rank);
            }
            WriteGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(base + PackReady + worker * Line), epoch);
            if (worker % 2 == 0 || worker / 2 < RemoteHosts * Stripes)
                RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + Sequence), epoch, rank);
            trace.mark(1);
        } else {
            if (Replica && worker < activeStripes(batch)) publishRoutes(ids, meta);
            if constexpr (Replica) fence<HardEvent::MTE3_S>();
            else PipeBarrier<PIPE_ALL>();
            trace.event(24);
            SyncAll<true>();
            trace.mark(1);
            exchange<false>();
            trace.mark(2);
            publishInputs();
            trace.mark(3);
        }
    }
};
#endif
}  // namespace MegaMoeImpl::EP64
