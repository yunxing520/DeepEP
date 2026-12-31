#pragma once

#include "kernel_operator.h"
#include <c_api/asc_simd.h>
#include <c_api/scalar_compute/scalar_load.h>
#include "transport.hpp"
#include "wave.hpp"

namespace MegaMoeImpl::EP64 {
// Visit the same compact M tiles on the producer and on the two consumers.
// The cursor advances monotonically, including past slots with no hits.
template<bool First, uint32_t TileRows>
struct ProjectionCursor {
    __gm__ uint32_t* counts;
    uint32_t batch;
    WaveCursor<First, TileRows> schedule{};
    uint32_t expert = 0, firstJob = 0, firstRow = 0, firstPair = 0;

    __aicore__ inline bool next(uint32_t job, ProjectionJob& block)
    {
        if constexpr (HostFold) return schedule.next(job, block);
        if constexpr (!Replica) {
            if (job >= projectionJobs(First, batch)) return false;
            block = projectionJob(First, batch, job);
            return true;
        }
        constexpr uint32_t columns = First ? PairColumns : H / Rotation;
        while (expert < Experts) {
            const uint32_t rows = asc_load_dev(counts + expert);
            const uint32_t jobs = (rows + TileRows - 1) / TileRows * columns;
            if (job < firstJob + jobs) {
                const uint32_t offset = (job - firstJob) / columns * TileRows;
                const uint32_t left = rows - offset;
                block = {expert, firstRow + offset, left < TileRows ? left : TileRows, job % columns * Rotation};
                if constexpr (!First) {
                    // Small batches use consecutive FC1 tiles per expert.
                    // A down tile needs only the hidden rows it consumes.
                    for (uint32_t pos = offset; pos < offset + block.count; pos += PairRows) {
                        const auto start = firstPair + pos / PairRows * PairColumns;
                        for (uint32_t col = PairGroup - 1; col < PairColumns; col += PairGroup)
                            schedule.wave.wait(PairReady, start + col);
                    }
                }
                return true;
            }
            firstJob += jobs;
            firstPair += (rows + PairRows - 1) / PairRows * PairColumns;
            firstRow += (rows + 15) / 16 * 16;
            ++expert;
        }
        return false;
    }
};
}  // namespace MegaMoeImpl::EP64

#ifdef __DAV_C310_CUBE__
#include "projection.hpp"
#elif defined(__DAV_C310_VEC__)
#include "quant.hpp"
#endif

namespace MegaMoeImpl::EP64 {
using namespace AscendC;
#ifdef __DAV_C310_VEC__
constexpr uint32_t RoutesUB = 200 * 1024, WeightsUB = RoutesUB + MaxSlots * 4;
static_assert(PairUB + PairRows * PairStride * sizeof(bfloat16_t) <= RoutesUB);
static_assert(WeightsUB + MaxSlots * 4 <= 248 * 1024);
constexpr uint32_t SlotBits = 12, SourceBits = 6, RowShift = SlotBits + SourceBits;
static_assert(MaxSlots == 1U << SlotBits && World == 1U << SourceBits && Rows < 1U << (32 - RowShift));

// Compact matching positions in token order. Only local hits need scalar
// histogram updates and insertion into the expert-ordered fold list.
__simd_vf__ inline void compactRoutes(__ubuf__ uint32_t* ids, __ubuf__ int32_t* hits,
                                     __ubuf__ int32_t* size, uint32_t items, uint32_t first)
{
    using namespace AscendC::Reg;
    auto full = CreateMask<int32_t, MaskPattern::ALL>();
    RegTensor<int32_t> total, one, index, selected;
    RegTensor<uint32_t> low, values;
    Duplicate(total, 0, full);
    Duplicate(one, 1, full);
    Duplicate(low, 65535U);
    ClearSpr<SpecialPurposeReg::AR>();
    UnalignRegForStore stream;
    for (uint32_t i = 0; i < items; i += 64) {
        uint32_t left = items - i;
        auto active = UpdateMask<uint32_t>(left);
        LoadAlign(values, ids + i);
        And(values, values, low, active);
        Adds(values, values, 0U - first, active);
        MaskReg match;
        Compares<uint32_t, AscendC::CMPMODE::LT>(match, values, Experts, active);
        Arange(index, static_cast<int32_t>(i));
        GatherMask<int32_t, AscendC::Reg::GatherMaskMode::STORE_REG>(selected, index, match);
        StoreUnAlign(hits, selected, stream);
        Add<int32_t, MaskMergeMode::MERGING>(total, total, one, match);
    }
    StoreUnAlignPost(hits, stream);
    RegTensor<int32_t> sum;
    Reduce<ReduceType::SUM>(sum, total, full);
    UnalignRegForStore tail;
    StoreUnAlign<int32_t, PostLiteral::POST_MODE_UPDATE>(size, sum, tail, 1U);
    StoreUnAlignPost(size, tail, 0);
}

// Each register covers one expert on all 64 sources. Reduce the full
// histogram and both worker prefixes from the same gathered values.
__simd_vf__ inline void rankPrefixes(__ubuf__ uint32_t* histogram, __ubuf__ uint32_t* result,
                                    uint32_t worker, uint32_t contributors)
{
    using namespace AscendC::Reg;
    auto full = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<int32_t> source;
    Arange(source, 0);
    RegTensor<uint32_t> offsets, values, sum, prefix, zero;
    Muls(offsets, reinterpret_cast<RegTensor<uint32_t>&>(source), 16U, full);
    Duplicate(zero, 0U);
    MaskReg before, beforeSecond, valid;
    Compares<uint32_t, AscendC::CMPMODE::LT>(before, offsets, worker * 16, full);
    if constexpr (HostFold)
        Compares<uint32_t, AscendC::CMPMODE::LT>(valid, offsets, contributors * 16, full);
    else
        Compares<uint32_t, AscendC::CMPMODE::LT>(beforeSecond, offsets, (worker + Vectors) * 16, full);
    UnalignRegForStore stream;
    for (uint16_t e = 0; e < Experts; ++e) {
        Gather(values, histogram + e, offsets, full);
        if constexpr (HostFold) Select(values, values, zero, valid);
        Reduce<ReduceType::SUM>(sum, values, full);
        StoreUnAlign<uint32_t, PostLiteral::POST_MODE_UPDATE>(result, sum, stream, 1U);
        Select(prefix, values, zero, before);
        Reduce<ReduceType::SUM>(sum, prefix, full);
        StoreUnAlign<uint32_t, PostLiteral::POST_MODE_UPDATE>(result, sum, stream, 1U);
        if constexpr (!HostFold) {
            Select(prefix, values, zero, beforeSecond);
            Reduce<ReduceType::SUM>(sum, prefix, full);
            StoreUnAlign<uint32_t, PostLiteral::POST_MODE_UPDATE>(result, sum, stream, 1U);
        }
    }
    StoreUnAlignPost(result, stream, 0);
}

struct Router : Gateway {
    uint32_t used = 0;

    __aicore__ inline void append(uint32_t source, uint32_t j, uint32_t id, uint32_t slot, uint32_t first,
                                  LocalTensor<uint32_t> routes, LocalTensor<float> coeff, LocalTensor<uint32_t> token,
                                  LocalTensor<uint32_t> hist, LocalTensor<float> weights)
    {
        const uint32_t t = j / TopK;
        const uint32_t e = id % Experts;
        const uint32_t row = e * Pitch + hist.GetValue(e);
        if (row >= (e + 1) * Pitch || used >= MaxSlots) trap();
        hist.SetValue(e, hist.GetValue(e) + 1);
        // Keep equal-token hits contiguous in local expert order, just
        // like the FP32 index_add loop in ep_combine_fold_golden.
        uint32_t pos = used++;
        while (pos > first && (routes.GetValue(pos - 1) >> RowShift) > row) {
            routes.SetValue(pos, routes.GetValue(pos - 1));
            coeff.SetValue(pos, coeff.GetValue(pos - 1));
            token.SetValue(pos, t);
            --pos;
        }
        routes.SetValue(pos, (row << RowShift) | (source << SlotBits) | slot);
        coeff.SetValue(pos, weights.GetValue(j));
        token.SetValue(pos, t);
    }

    // Scan each source once. Keep only local hits while the per-source
    // histogram supplies the exclusive prefix for the row GETs.
    __aicore__ inline void dispatch(GM_ADDR counts)
    {
        auto ids = ub<uint32_t>(8192, MaxSlots);
        auto weights = ub<float>(40960, MaxSlots);
        auto hist = ub<uint32_t>(28672, World * 16);
        auto routes = ub<uint32_t>(RoutesUB, MaxSlots);
        auto coeff = ub<float>(WeightsUB, MaxSlots);
        auto token = ub<uint32_t>(65536, MaxSlots);
        uint32_t begin[(World + Vectors - 1) / Vectors] = {};
        for (uint32_t source = worker; source < World; source += Vectors) {
            const auto route = localRoute(rank, source);
            if (Replica && route.peer != rank)
                RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + SourceReady + source * Line),
                               epoch, route.peer);
            if (Replica && peerBase(route.peer)) continue;
            fetch(route, route.metadata, route.input + batch * (TokenBytes - RouteBytes), batch * RouteBytes);
        }
        for (uint32_t source = worker; source < World; source += Vectors) {
            const auto route = localRoute(rank, source);
            fence<HardEvent::S_MTE2>();
            trace.event(39 + 2 * (source / Vectors));
            auto* peer = Replica ? peerBase(route.peer) : nullptr;
            if (!peer) drain(route);
            auto* metadata = peer ? peer + route.input + batch * PayloadBytes : base + route.metadata;
            DataCopy(ids, gm<uint32_t>(metadata), batch * TopK);
            DataCopy(weights, gm<float>(metadata + batch * TopK * 4), batch * TopK);
            fence<HardEvent::MTE2_S>();
            trace.event(40 + 2 * (source / Vectors));
            begin[source / Vectors] = used;
            for (uint32_t i = 0; i < 16; ++i) hist.SetValue(i, 0);
            if constexpr (Replica) {
                auto hits = ub<int32_t>(96 * 1024, MaxSlots);
                auto size = ub<int32_t>(120 * 1024, 8);
                fence<HardEvent::MTE2_V>();
                fence<HardEvent::S_V>();
                asc_vf_call<compactRoutes>(reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()),
                                           reinterpret_cast<__ubuf__ int32_t*>(hits.GetPhyAddr()),
                                           reinterpret_cast<__ubuf__ int32_t*>(size.GetPhyAddr()), batch * TopK,
                                           rank * Experts);
                fence<HardEvent::V_S>();
                uint32_t previous = MaxBatch, first = used;
                const uint32_t n = size.GetValue(0);
                for (uint32_t hit = 0; hit < n; ++hit) {
                    const uint32_t j = hits.GetValue(hit);
                    const uint32_t record = ids.GetValue(j);
                    if (previous != j / TopK) {
                        previous = j / TopK;
                        first = used;
                    }
                    append(source, j, record & 0xffffU, record >> 16, first, routes, coeff, token, hist, weights);
                }
            } else {
                // Each stripe is compacted separately in token / first-slot order.
                uint32_t next = 0;
                for (uint32_t t = 0; t < batch; ++t) {
                    if (t % stripeTokens(batch) == 0) next = t * TopK;
                    uint32_t seen = 0, first = used, slot = 0;
                    for (uint32_t k = 0; k < TopK; ++k) {
                        const uint32_t j = t * TopK + k;
                        const uint32_t id = ids.GetValue(j);
                        if (id >= World * Experts) trap();
                        const uint32_t owner = id / Experts;
                        if (owner / Lanes != host()) continue;
                        const uint32_t bit = 1U << (owner % Lanes);
                        if (!(seen & bit)) {
                            seen |= bit;
                            if (owner == rank) slot = next;
                            ++next;
                        }
                        if (owner != rank) continue;
                        append(source, j, id, slot, first, routes, coeff, token, hist, weights);
                    }
                }
            }
            fence<HardEvent::S_MTE3>();
            DataCopy(gm<uint32_t>(base + Histogram + source * 64), hist, 16);
            fence<HardEvent::MTE3_S>();
        }
        if constexpr (!Replica) PipeBarrier<PIPE_ALL>();
        trace.mark(4);
        SyncAll<true>();
        trace.event(29);
        DataCopy(hist, gm<uint32_t>(base + Histogram), World * 16);
        fence<HardEvent::MTE2_S>();
        auto offsets = ub<uint32_t>(32768, 16);
        auto rowBases = ub<uint32_t>(32832, 16);
        auto prefixTable = ub<uint32_t>(33024, 64);
        if constexpr (Replica) {
            fence<HardEvent::MTE2_V>();
            asc_vf_call<rankPrefixes>(reinterpret_cast<__ubuf__ uint32_t*>(hist.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ uint32_t*>(prefixTable.GetPhyAddr()), worker, World);
            fence<HardEvent::V_S>();
        }
        if (Replica || worker == 0) {
            uint32_t baseRow = 0;
            for (uint32_t i = Experts; i < 16; ++i) offsets.SetValue(i, 0);
            for (uint32_t e = 0; e < Experts; ++e) {
                uint32_t total = 0;
                if constexpr (Replica) {
                    total = prefixTable.GetValue(e * 3);
                    rowBases.SetValue(e, baseRow);
                    baseRow += (total + 15) / 16 * 16;
                    if (baseRow > Rows) trap();
                } else {
                    for (uint32_t s = 0; s < World; ++s) total += hist.GetValue(s * 16 + e);
                    if (total != rowsFor(batch, e)) trap();
                }
                offsets.SetValue(e, total);
            }
        }
        if (worker == 0) {
            fence<HardEvent::S_MTE3>();
            DataCopy(gm<uint32_t>(counts), offsets, 16);
            fence<HardEvent::MTE3_S>();
        }
        trace.mark(5);
        // A source's equal-token hits are consecutive and have identical H256
        // payloads. Reuse the first completed row locally for later experts.
        auto duplicates = ub<uint32_t>(8192, MaxSlots);
        uint32_t copies = 0;
        for (uint32_t source = worker; source < World; source += Vectors) {
            const auto route = localRoute(rank, source);
            const uint32_t end = source + Vectors < World ? begin[source / Vectors + 1] : used;
            if (begin[source / Vectors] == end) continue;
            for (uint32_t e = 0; e < Experts; ++e) {
                uint32_t prefix = Replica ? rowBases.GetValue(e) : e * Pitch;
                if constexpr (Replica) prefix += prefixTable.GetValue(e * 3 + 1 + source / Vectors);
                else for (uint32_t s = 0; s < source; ++s) prefix += hist.GetValue(s * 16 + e);
                offsets.SetValue(e, prefix);
            }
            uint32_t prevToken = MaxBatch, prevRow = 0;
            for (uint32_t i = begin[source / Vectors]; i < end; ++i) {
                const uint32_t record = routes.GetValue(i);
                const uint32_t e = (record >> RowShift) / Pitch;
                const uint32_t row = offsets.GetValue(e) + (record >> RowShift) % Pitch;
                if (row >= Rows) trap();
                routes.SetValue(i, (record & ((1U << RowShift) - 1)) | (row << RowShift));
                const uint32_t t = token.GetValue(i);
                if (Replica && t == prevToken) {
                    duplicates.SetValue(copies++, (row << 16) | prevRow);
                    continue;
                }
                prevToken = t;
                prevRow = row;
                if constexpr (Replica) {
                    fetch(route, Dispatch + row * PayloadBytes, route.input + t * PayloadBytes, PayloadBytes);
                } else {
                    fetch(route, Dispatch + row * CodeBytes, route.input + t * CodeBytes, CodeBytes);
                    fetch(route, DispatchScale + row * ScaleBytes, route.input + batch * CodeBytes + t * ScaleBytes,
                          ScaleBytes);
                }
            }
        }
        // All remote GETs must complete before the mixed-core GMM1 barrier.
        trace.mark(6);
        for (uint32_t source = worker; source < World; source += Vectors)
            drain(localRoute(rank, source));
        trace.event(30);
        for (uint32_t i = 0; i < copies; ++i) {
            const uint32_t pair = duplicates.GetValue(i);
            const uint32_t dst = pair >> 16, src = pair & 65535;
            copy(base + Dispatch + dst * PayloadBytes, base + Dispatch + src * PayloadBytes, PayloadBytes);
        }
        trace.mark(7);
        trace.counter(18, used);
    }

    // Overlap the return schedule with GMM2. The gateway counts outbound
    // packets while the original source builds a rank-sorted gather list.
    __aicore__ inline uint32_t planReturns() const
    {
        const uint32_t remote = worker / Stripes, stripe = worker % Stripes;
        const uint32_t start = stripe * stripeTokens(batch);
        if (remote >= Hosts || start >= batch) return 0;
        const uint32_t tokens = stripeTokens(batch) < batch - start ? stripeTokens(batch) : batch - start;
        const uint32_t offset = Inputs + remote * InputBytes + batch * (TokenBytes - RouteBytes);
        auto ids = ub<uint32_t>(0, MaxSlots);
        auto order = ub<uint32_t>(16384, MaxSlots);
        DataCopy(ids, gm<uint32_t>(base + offset + start * TopK * 4), tokens * TopK);
        fence<HardEvent::MTE2_S>();
        uint32_t counts[Hosts] = {};
        for (uint32_t t = 0; t < tokens; ++t) {
            uint64_t seen = 0;
            const uint32_t begin = t * TopK;
            uint32_t end = begin;
            for (uint32_t k = 0; k < TopK; ++k) {
                const uint32_t owner = (ids.GetValue(begin + k) & 0xffffU) / Experts;
                const uint64_t bit = 1ULL << owner;
                if (seen & bit) continue;
                seen |= bit;
                const uint32_t slot = start * TopK + counts[owner / Lanes]++;
                if (remote != host()) continue;
                const uint32_t key = (owner << SlotBits) | slot;
                uint32_t i = end++;
                while (i > begin && order.GetValue(i - 1) > key) {
                    order.SetValue(i, order.GetValue(i - 1));
                    --i;
                }
                order.SetValue(i, key);
            }
            if (remote == host())
                for (uint32_t i = end; i < begin + TopK; ++i) order.SetValue(i, InvalidSlot);
        }
        if (remote == host()) {
            fence<HardEvent::S_MTE3>();
            DataCopy(gm<uint32_t>(base + FoldPlan + start * TopK * 4), order, tokens * TopK);
            if constexpr (Replica) fence<HardEvent::MTE3_S>();
        }
        return counts[host()];
    }

    __aicore__ inline void activate(float clamp, GM_ADDR counts, Wave wave = {}) const
    {
        const uint32_t subBlock = worker % 2;
        const uint32_t empty = subBlock * SecondAiv | PairEmpty;
        if (HostFold && subBlock) return;
        auto hidden = ub<bfloat16_t>(HiddenOffset, QuantRows * Rotation);
        Activation::GatedActivationTileContext<bfloat16_t> tile{};
        tile.output = reinterpret_cast<__ubuf__ bfloat16_t*>(hidden.GetPhyAddr());
        tile.inputRowStrideElements = PairStride;
        tile.outputRowStrideElements = Rotation;
        tile.fullVectorLoopCount = Rotation / 64;
        trace.waveEvent(wave.index, 7);
        asc_sync_intra_arrive(PIPE_MTE3, empty);
        if constexpr (HostFold) asc_sync_intra_arrive(PIPE_MTE3, PairEmpty + 1);
        constexpr uint32_t workers = HostFold ? Cubes : Vectors;
        ProjectionCursor<true, PairRows> cursor{reinterpret_cast<__gm__ uint32_t*>(counts), batch, {wave}};
        const uint32_t rowBase = wave.bank() * WaveRows;
        ProjectionJob block;
        uint64_t active = 0, rows = 0;
        for (uint32_t job = worker / 2 + subBlock * Cubes; cursor.next(job, block); job += workers) {
            trace.tileEvent(pairTraceSlot(job / workers));
            const uint32_t slot = HostFold ? (job / workers) % 2 : 0;
            auto src = ub<bfloat16_t>(PairUB + slot * PairBytes, PairRows * PairStride);
            asc_sync_intra_wait(PIPE_MTE2, PairFull + slot);
#ifdef DEEPEP_EP64_CORE_TRACE
            fence<HardEvent::MTE2_S>();
            trace.tileEvent(pairTraceSlot(job / workers) + 1);
            if (job < workers) trace.waveEvent(wave.index, 8);
#endif
            fence<HardEvent::MTE2_V>();
#ifdef DEEPEP_EP64_TRACE
            const auto startCycle = GetSystemCycle();
#endif
            uint32_t bank = 0;
            if constexpr (HostFold) {
                SetFlag<HardEvent::MTE3_V>(0);
                SetFlag<HardEvent::MTE3_V>(1);
            }
            for (uint32_t start = 0; start < block.count; start += QuantRows) {
                const uint32_t left = block.count - start;
                tile.rowLoopCount = left < QuantRows ? left : QuantRows;
                tile.gate = reinterpret_cast<__ubuf__ bfloat16_t*>(src.GetPhyAddr()) + start * PairStride;
                tile.up = tile.gate + Rotation;
                if constexpr (!Replica) {
                    Activation::RunSwiGLU<bfloat16_t, false, false>(tile, {clamp});
                    PipeBarrier<PIPE_V>();
                }
                asc_vf_call<rotate256>(tile.output, static_cast<uint16_t>(tile.rowLoopCount), tile.gate, clamp);
                if (left <= QuantRows) {
                    // Quantization now needs only the private rotated values.
                    fence<HardEvent::V_MTE3>();
                    asc_sync_intra_arrive(PIPE_MTE3, empty + slot);
                }
                PipeBarrier<PIPE_V>();
                const uint32_t offset = (rowBase + block.row + start) * I + block.col;
                quantizeRotated(hidden, tile.rowLoopCount, base + (HostFold ? WaveHidden : Hidden) + offset / 2,
                                 base + (HostFold ? WaveScale : HiddenScale) + offset / ScaleGroup, bank);
                if constexpr (HostFold) bank ^= 1;
            }
            if constexpr (HostFold) {
                WaitFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(1);
                fence<HardEvent::MTE3_S>();
                wave.publishPair(cursor.schedule.pair);
                if (cursor.schedule.otherPair != InvalidSlot)
                    wave.publishPair(cursor.schedule.otherPair);
            } else if constexpr (Replica) {
                fence<HardEvent::MTE3_S>();
                wave.publishPair(job);
            }
#ifdef DEEPEP_EP64_TRACE
            active += GetSystemCycle() - startCycle;
            rows += block.count;
            trace.tileEvent(pairTraceSlot(job / workers) + 2);
#endif
        }
        if constexpr (HostFold) {
            asc_sync_intra_wait(PIPE_MTE2, DrainedCredit);
            fence<HardEvent::MTE2_S>();
        }
        if constexpr (HostFold) {
#ifdef DEEPEP_EP64_CORE_TRACE
            trace.waveEvent(wave.index, 9);
            trace.waveValue(wave.index, 10, active);
            trace.waveValue(wave.index, 11, rows);
#endif
        } else {
            trace.counter(19, active);
            trace.counter(20, rows);
        }
    }

    // The same odd AIV owns each (source, stripe) queue until CQ drain.
    __aicore__ inline Gateway queue(Slice slice) const
    {
        Gateway owner = *this;
        owner.worker = sourceHost(host(), slice.peer) * Stripes + slice.stripe;
        return owner;
    }

    __aicore__ inline void sendInput(bool tail) const
    {
        const uint32_t owner = worker / 2;
        if (owner >= RemoteHosts * InputQueues) return;
        const auto own = remoteSlice(owner);
        // Preserve stripe boundaries and per-stripe commits, but post
        // successive stripes to the same ordered send queue. No dependency
        // on the reverse direction is needed to give the first PUT priority.
        for (uint32_t stripe = own.stripe; stripe < Stripes; stripe += InputQueues) {
            if (tail != (stripe >= FirstSubmit)) continue;
            if (!tail && own.stripe >= LaunchStripes && own.stripe == stripe) {
                const auto source = sourceHost(host(), own.peer);
                const auto gate = transfer(false, host(), source, stripe % LaunchStripes, batch, 0);
                RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + gate.wait), epoch,
                               gatewayRank(source, stripe % LaunchStripes));
            }
            RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + PackReady +
                           (MetadataPackers + stripe) * Line), epoch, rank);
            trace.waveEvent(0, 26);
            queue({own.peer, stripe}).exchange<false>();
            trace.waveEvent(0, 27);
        }
    }

    __aicore__ inline void announce(uint32_t region, uint32_t slot, uint32_t qp) const
    {
        const auto other = worker / 2;
        const uint32_t offset = region + (slot * Lanes + lane()) * Line;
        if (other != lane()) signal(localRoute(rank, qp * Lanes + other), offset);
        else WriteGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(base + offset), epoch);
    }

    // Hits are in token order. Consecutive experts of the same token use
    // the first copy of that row in this buffer.
    __aicore__ inline void fetchRows(LocalTensor<uint8_t> stage, LocalTensor<int32_t> hits,
                                    uint32_t count, const uint64_t* inputs, const uint32_t* spans,
                                    uint32_t& piece) const
    {
        uint32_t previous = InvalidSlot;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t t = hits.GetValue(i) / TopK;
            if (t == previous) continue;
            previous = t;
            while (t >= spans[piece + 1]) ++piece;
            auto* src = reinterpret_cast<GM_ADDR>(inputs[piece]) + (t - spans[piece]) * PayloadBytes;
            DataCopy(stage[i * PayloadBytes], gm<uint8_t>(src), PayloadBytes);
        }
    }

    // Observe only the remote GM flags consumed by this worker. DMA
    // snapshots bypass the scalar cache. The S_MTE2 fence orders payload
    // reads after inspecting the matching replay generation.
    __aicore__ inline uint32_t committed(LocalTensor<uint32_t> flags, const uint64_t* markers,
                                         uint32_t count, uint32_t pending) const
    {
        fence<HardEvent::S_MTE2>();
        for (uint32_t i = 0; i < count; ++i)
            if (pending & (1U << i))
                DataCopy(flags[i * 8], gm<uint32_t>(reinterpret_cast<GM_ADDR>(markers[i])), 8);
        fence<HardEvent::MTE2_S>();
        uint32_t available = 0;
        for (uint32_t i = 0; i < count; ++i)
            if ((pending & (1U << i)) && flags.GetValue(i * 8) == epoch)
                available |= 1U << i;
        if (available) fence<HardEvent::S_MTE2>();
        return available;
    }

    __aicore__ inline void gatherSource(uint32_t group) const
    {
        const uint32_t readers = group == 3 ? ThirdReaders : Cubes;
        const uint32_t id = worker / 2 - (Cubes - readers);
        const auto segment = segmentFor(group);
        // Use a uniform virtual pitch to assign pieces without a prefix
        // scan. Only the actual rows enter the local ID list and DMA map.
        const uint32_t width = (batch + Stripes - 1) / Stripes;
        const Wave wave{base, epoch, phaseFor(group)};
        const uint32_t stripes = gatherStripes(group);
        const uint32_t total = stripes * Lanes * width;
        const uint32_t first = id * total / readers;
        const uint32_t length = (id + 1) * total / readers - first;
        const uint32_t laneRows = stripes * width;
        const uint32_t firstLane = first / laneRows;
        const uint32_t lastLane = (first + length - 1) / laneRows;
        // A peer's input spans fewer than two worker widths. At most
        // three adjacent workers can touch it, giving each a unique QP.
        const uint32_t qp = id % 3;
        const bool direct = ((DirectGroups >> group) & 1U) && firstLane != lane() && lastLane != lane();
        trace.waveEvent(wave.index, 0);
        if (group && id < segment.count) {
            // Observe every incoming commit locally before the stripe
            // planner uses it. Peer readers sample the same ordered GM
            // record directly, independent of this AIV's current phase.
            const auto slice = remoteSlice(segment.first + id);
            const auto source = sourceHost(host(), slice.peer);
            const auto input = transfer(false, host(), source, slice.stripe, batch, 0);
            RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + input.wait), epoch,
                           gatewayRank(source, slice.stripe));
            trace.waveEvent(wave.index, 25);
        }
        constexpr uint32_t entries = 4096;
        constexpr uint32_t maxPieces = entries / (TopK * MaxStripeTokens) + 1;
        static_assert(((MaxGatherStripes * Lanes * MaxStripeTokens + Cubes - 1) / Cubes) * TopK <= entries);
        auto ids = ub<uint32_t>(0, entries);
        auto stripeFlags = ub<uint32_t>(16384, maxPieces * 8);
        auto hits = ub<int32_t>(20480, entries);
        auto size = ub<int32_t>(40960, 8);
        auto hist = ub<uint32_t>(41472, World * 16);
        auto prefixes = ub<uint32_t>(45568, 64);
        auto index = ub<uint32_t>(46080, entries);
        auto plan = ub<uint64_t>(63488, 12);
        constexpr uint32_t chunk = 32;
        auto stage = ub<uint8_t>(67584, 2 * chunk * PayloadBytes);
        static_assert(67584 + 2 * chunk * PayloadBytes <= 248 * 1024);
        uint64_t inputs[maxPieces] = {}, maps[maxPieces] = {};
        uint32_t lanes[maxPieces];
        uint32_t spans[maxPieces + 1] = {}, segments = 0;
        uint64_t markers[maxPieces], addresses[maxPieces];
        // Keep the prefix order deterministic when the NICs deliver
        // stripes in a different order.
        for (uint32_t start = first; start < first + length;) {
            const uint32_t piece = start / width;
            const uint32_t peer = host() * Lanes + piece / stripes;
            const auto slice = gatherSlice(group, piece % stripes);
            const uint32_t source = sourceHost(host(), slice.peer);
            const uint32_t t = start % width;
            const uint32_t left = first + length - start;
            const uint32_t actual = stripeWidth(batch, slice.stripe);
            const uint32_t rows = actual - t < left ? actual - t : left;
            start += width - t < left ? width - t : left;
            if (!rows) continue;
            auto* ptr = peerBase(peer);
            const uint32_t token = stripeBegin(batch, slice.stripe);
            auto* input = ptr + Inputs + source * InputBytes + token * TokenBytes;
            auto* payload = input + actual * RouteBytes + t * PayloadBytes;
            lanes[segments] = peer % Lanes;
            inputs[segments] = direct ? static_cast<uint64_t>(payload - ptr) : reinterpret_cast<uint64_t>(payload);
            maps[segments] = reinterpret_cast<uint64_t>(ptr + WaveMap +
                (source * Lanes + lane()) * MetadataStride + (token + t) * TopK * 4);
            addresses[segments] = reinterpret_cast<uint64_t>(input + t * TopK * 4);
            const uint32_t marker = slice.peer ? transfer(false, host(), source, slice.stripe, batch, 0).wait
                                               : PackReady + (MetadataPackers + slice.stripe) * Line;
            markers[segments] = reinterpret_cast<uint64_t>(ptr + marker);
            spans[segments + 1] = spans[segments] + rows;
            ++segments;
        }
        {
            uint32_t pending = (1U << segments) - 1;
            const uint64_t start = GetSystemCycle();
            while (pending) {
                const uint32_t available = committed(stripeFlags, markers, segments, pending);
                if (available && pending == (1U << segments) - 1) trace.waveEvent(wave.index, 1);
                for (uint32_t i = 0; i < segments; ++i) {
                    if (!(available & (1U << i))) continue;
                    auto* route = reinterpret_cast<GM_ADDR>(addresses[i]);
                    DataCopy(ids[spans[i] * TopK], gm<uint32_t>(route), (spans[i + 1] - spans[i]) * TopK);
                }
                pending &= ~available;
                if (pending && GetSystemCycle() - start > MEGAMOE_ROCE_WAIT_TIMEOUT_CYCLES) trap();
            }
        }
        fence<HardEvent::MTE2_V>();
        trace.waveEvent(wave.index, 2);
        asc_vf_call<compactRoutes>(reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()),
                                   reinterpret_cast<__ubuf__ int32_t*>(hits.GetPhyAddr()),
                                   reinterpret_cast<__ubuf__ int32_t*>(size.GetPhyAddr()), spans[segments] * TopK,
                                   rank * Experts);
        fence<HardEvent::V_S>();
        for (uint32_t i = 0; i < 16; ++i) hist.SetValue(i, 0);
        const uint32_t n = size.GetValue(0);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t e = ids.GetValue(hits.GetValue(i)) % Experts;
            hist.SetValue(e, hist.GetValue(e) + 1);
        }
        auto* table = base + WaveHist + group * Cubes * 64;
        fence<HardEvent::S_MTE3>();
        DataCopy(gm<uint32_t>(table + id * 64), hist, 16);
        fence<HardEvent::MTE3_S>();
        wave.publishReader(HistogramReady, group, id, readers);
        trace.waveEvent(wave.index, 3);
        // Source addresses are already known. Hide the first row reads
        // behind the other workers' scans and the expert prefix calculation.
        uint32_t piece = 0;
        if (!direct) fetchRows(stage, hits, n < chunk ? n : chunk, inputs, spans, piece);
        wave.waitReaders(HistogramReady, group, readers);
        fence<HardEvent::S_MTE2>();
        trace.waveEvent(wave.index, 28);
        DataCopy(hist, gm<uint32_t>(table), readers * 16);
        fence<HardEvent::MTE2_V>();
        asc_vf_call<rankPrefixes>(reinterpret_cast<__ubuf__ uint32_t*>(hist.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ uint32_t*>(prefixes.GetPhyAddr()), id, readers);
        fence<HardEvent::V_S>();
        // G1 appends to the local spans. Subsequent remote groups append
        // to a compact bank, and only depend on the preceding layout.
        const bool append = group == 1 || group > 2;
        if (append) wave.wait(LayoutReady, group - 1);
        uint32_t cursor = append ? wave.span(group - 1, Experts - 1).end() : 0;
        uint32_t pair = 0, spare = SpareRows;
        ExpertOrder order;
        for (uint32_t e = 0; e < Experts; ++e) {
            const uint32_t count = prefixes.GetValue(e * 2);
            const auto prev = group == 1 || group == DownPhases ? wave.span(group - 1, e) : SourceSpan{};
            const auto span = placeSpan(cursor, pair, spare, count, group, prev);
            hist.SetValue(e, count);
            hist.SetValue(16 + e, span.row + prefixes.GetValue(e * 2 + 1));
            if (id == 0) {
                plan.SetValue(e, span.packed());
                order.add(e, count);
            }
        }
        if (cursor > WaveRows || pair > MaxGroupPairs) trap();
        if (id == 0) {
            plan.SetValue(Experts, order.packed());
            fence<HardEvent::S_MTE3>();
            DataCopy(gm<uint64_t>(base + WavePlans + group * 256), plan, 12);
            DataCopy(gm<uint32_t>(base + WaveCounts + group * 64), hist, 16);
            fence<HardEvent::MTE3_S>();
            wave.publish(LayoutReady, group);
        }
        trace.waveEvent(wave.index, 4);
        const uint32_t destination = WaveInput + wave.bank() * WaveRows * PayloadBytes;
        if (direct) {
            // Place complete MXFP4 rows at their expert offsets without
            // staging the payload in UB. The DMA runs during map writeback.
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t j = hits.GetValue(i);
                const uint32_t token = j / TopK;
                const uint32_t e = ids.GetValue(j) % Experts;
                const uint32_t row = hist.GetValue(16 + e);
                hist.SetValue(16 + e, row + 1);
                index.SetValue(j, row);
                while (token >= spans[piece + 1]) ++piece;
                const uint32_t offset = inputs[piece] + (token - spans[piece]) * PayloadBytes;
                fetch(localRoute(rank, qp * Lanes + lanes[piece]), destination + row * PayloadBytes,
                      offset, PayloadBytes);
            }
        } else {
            auto* dest = base + destination;
            // MTE2 reads the next chunk while MTE3 scatters the previous
            // one. Neighboring TopK hits for a token share a single peer read.
            for (uint32_t slot = 0; slot < 2; ++slot) SetFlag<HardEvent::MTE3_MTE2>(slot);
            for (uint32_t start = 0; start < n; start += chunk) {
                const auto slot = (start / chunk) % 2;
                const uint32_t count = n - start < chunk ? n - start : chunk;
                WaitFlag<HardEvent::MTE3_MTE2>(slot);
                if (start) fetchRows(stage[slot * chunk * PayloadBytes], hits[start], count, inputs, spans, piece);
                for (uint32_t i = 0; i < count; ++i) {
                    const uint32_t j = hits.GetValue(start + i);
                    const uint32_t e = ids.GetValue(j) % Experts;
                    const uint32_t row = hist.GetValue(16 + e);
                    hist.SetValue(16 + e, row + 1);
                    index.SetValue(j, row);
                }
                fence<HardEvent::MTE2_MTE3>();
                uint32_t inputRow = 0;
                uint32_t previous = InvalidSlot;
                for (uint32_t i = 0; i < count; ++i) {
                    const uint32_t j = hits.GetValue(start + i);
                    const uint32_t row = index.GetValue(j);
                    if (j / TopK != previous) inputRow = slot * chunk + i;
                    previous = j / TopK;
                    DataCopy(gm<uint8_t>(dest + row * PayloadBytes), stage[inputRow * PayloadBytes], PayloadBytes);
                }
                SetFlag<HardEvent::MTE3_MTE2>(slot);
            }
            for (uint32_t slot = 0; slot < 2; ++slot) WaitFlag<HardEvent::MTE3_MTE2>(slot);
        }
        fence<HardEvent::S_MTE3>();
        for (uint32_t i = 0; i < segments; ++i) {
            DataCopy(gm<uint32_t>(reinterpret_cast<GM_ADDR>(maps[i])), index[spans[i] * TopK],
                     (spans[i + 1] - spans[i]) * TopK);
        }
        if (direct) {
            for (uint32_t target = firstLane; target <= lastLane; ++target)
                drain(localRoute(rank, qp * Lanes + target));
        }
        fence<HardEvent::MTE3_S>();
        trace.waveEvent(wave.index, 29);
        wave.publishReader(GatherReady, group, id, readers);
        if (id == 0) {
            wave.waitReaders(GatherReady, group, readers);
            wave.publish(GroupReady, group);
        }
        trace.waveEvent(wave.index, 5);
#ifdef DEEPEP_EP64_CORE_TRACE
        trace.waveValue(wave.index, 6, n);
#endif
    }

    // Plan each producer-weighted stripe once. The gateway computes send slots
    // from the source's IDs and receive slots from its own IDs.
    __aicore__ inline void planSource(uint32_t group) const
    {
        const auto task = foldTask(worker, group);
        if (worker / 2 != (group ? task.slice.owner() : task.slice.stripe)) return;
        const auto source = sourceHost(host(), task.slice.peer);
        const auto first = stripeBegin(batch, task.slice.stripe);
        const auto width = stripeWidth(batch, task.slice.stripe);
        // Give each stripe its own aligned slot table, including when the
        // actual number of tokens is not a multiple of eight (e.g. BS456).
        const uint32_t address = (source * MaxBatch + task.slice.stripe * MaxStripeTokens) * 4;
        auto ids = ub<uint32_t>(0, MaxStripeTokens * TopK);
        auto own = ub<uint32_t>(4096, MaxStripeTokens * TopK);
        auto slots = ub<uint32_t>(8192, MaxStripeTokens);
        auto receive = ub<uint32_t>(8704, MaxStripeTokens);
        auto cuts = ub<uint32_t>(9216, CutEntries);
        auto* meta = base + Inputs + first * TokenBytes;
        // Later local stripes are planned before their compute gather.
        if (!group && task.slice.stripe >= LocalFirst)
            RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + PackReady +
                           (MetadataPackers + task.slice.stripe) * Line), epoch, rank);
        DataCopy(ids, gm<uint32_t>(meta + source * InputBytes), width * TopK);
        if (group) DataCopy(own, gm<uint32_t>(meta + host() * InputBytes), width * TopK);
        fence<HardEvent::MTE2_S>();
        uint32_t cost[MaxStripeTokens + 1] = {};
        uint32_t packets = 0, incoming = 0;
        for (uint32_t t = 0; t < width; ++t) {
            uint32_t hits = 0, remote = 0;
            for (uint32_t j = 0; j < TopK; ++j) {
                hits += ids.GetValue(t * TopK + j) / (Lanes * Experts) == host();
                if (group) remote |= own.GetValue(t * TopK + j) / (Lanes * Experts) == source;
            }
            if (!group) remote = hits != 0;
            slots.SetValue(t, hits ? first + packets : InvalidSlot);
            receive.SetValue(t, remote ? first + incoming : InvalidSlot);
            packets += hits != 0;
            incoming += remote;
            cost[t + 1] = cost[t] + foldCost(hits);
            if ((t + 1) % ReturnRows == 0 || t + 1 == width)
                cuts.SetValue(PacketOffset + t / ReturnRows, packets);
        }
        const auto workers = task.workers;
        // Reserve the first complete return window for the QP owner.
        // Cost-balance the remaining rows across the later producers.
        const uint32_t prefix = group == 1 && width >= 2 * ReturnRows ? ReturnRows : 0;
        for (uint32_t i = 0; i <= workers; ++i)
            cuts.SetValue(i, splitStripe(cost, width, workers, i, prefix, group + 1 == DownPhases));
        const uint32_t slot = task.slice.slot();
        fence<HardEvent::S_MTE3>();
        DataCopy(gm<uint32_t>(base + WaveSlots + address), slots, MaxStripeTokens);
        DataCopy(gm<uint32_t>(base + WaveReceive + address), receive, MaxStripeTokens);
        DataCopy(gm<uint32_t>(base + WaveCuts + slot * CutEntries * 4), cuts, CutEntries);
        fence<HardEvent::MTE3_S>();
        Wave{base, epoch, phaseFor(group)}.publish(PlanReady, slot);
        if (group) trace.waveValue(phaseFor(group), 7, packets);
    }

    // Map visibility and FC2 completion have separate dependencies. A
    // gateway can prepare the read list while the corresponding AICs run.
    __aicore__ inline void announceMaps(uint32_t phase) const
    {
        if (worker / 2 >= Lanes) return;
        const Wave wave{base, epoch, phase};
        if (phase == 0) wave.wait(GroupReady, 0);
        wave.wait(GroupReady, phase + 1);
        announce(MapReady, phase, 3);
    }

    static constexpr uint32_t chunkRows = 12;
    static constexpr uint32_t foldTokens = 16;
    static constexpr uint32_t flagStart = 12800;
    static constexpr uint32_t sumStart = flagStart + foldTokens * TopK * 32;
    static_assert(sumStart + (H + 64) * sizeof(float) <= 36864);

    // Take one snapshot for the whole fold window. On ready windows the
    // following banks can issue BF16 reads without another MTE2_S round trip.
    __aicore__ inline void probeWindow(LocalTensor<uint32_t> flags, LocalTensor<uint32_t> map,
                                      const uint64_t* peers, const uint16_t* positions,
                                      uint32_t hits, uint32_t entries, uint32_t bank) const
    {
        fence<HardEvent::S_MTE2>();
        for (uint32_t i = 0; i < hits; ++i) {
            const uint32_t laneId = positions[i] >> 8;
            const uint32_t index = positions[i] & 255;
            const uint32_t row = bank * WaveRows + map.GetValue(laneId * entries + index);
            const uint64_t address = peers[laneId] + RowReady + (row / SectorRows) * Line;
            DataCopy(flags[i * 8], gm<uint32_t>(reinterpret_cast<GM_ADDR>(address)), 8);
        }
        fence<HardEvent::MTE2_S>();
        fence<HardEvent::S_MTE2>();
    }

    // The row flags live in the same peer GM as the BF16 outputs. Fetch
    // ready contributions immediately, retaining their original TopK slots
    // so out-of-order DMA completion cannot change FP32 accumulation order.
    __aicore__ inline void readContributions(LocalTensor<bfloat16_t> rows, LocalTensor<float> coeff,
                                            LocalTensor<uint32_t> map, LocalTensor<float> weights,
                                            const uint64_t* peers, const uint16_t* positions,
                                            uint32_t count, uint32_t entries, uint32_t bank,
                                            LocalTensor<uint32_t> flags) const
    {
        uint64_t markers[2 * chunkRows], data[2 * chunkRows];
        const uint32_t bankRow = bank * WaveRows;
        uint32_t pending = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t laneId = positions[i] >> 8;
            const uint32_t index = positions[i] & 255;
            const uint32_t row = bankRow + map.GetValue(laneId * entries + index);
            data[i] = peers[laneId] + WaveDown + row * H * 2;
            coeff.SetValue(i, weights.GetValue(index));
            if (flags.GetValue(i * 8) == epoch) {
                DataCopy(rows[i * H], gm<bfloat16_t>(reinterpret_cast<GM_ADDR>(data[i])), H);
            } else {
                markers[i] = peers[laneId] + RowReady + (row / SectorRows) * Line;
                pending |= 1U << i;
            }
        }
        if (!pending) return;
        const uint64_t start = GetSystemCycle();
        while (pending) {
            const uint32_t available = committed(flags, markers, count, pending);
            if (available) {
                for (uint32_t i = 0; i < count; ++i)
                    if (available & (1U << i))
                        DataCopy(rows[i * H], gm<bfloat16_t>(reinterpret_cast<GM_ADDR>(data[i])), H);
                pending &= ~available;
            }
            if (pending && GetSystemCycle() - start > MEGAMOE_ROCE_WAIT_TIMEOUT_CYCLES) trap();
        }
    }

    __aicore__ inline void foldSource(uint32_t group, uint32_t& ready) const
    {
        const auto task = foldTask(worker, group);
        const auto stripe = task.slice.stripe;
        const auto part = task.part;
        const auto firstToken = stripeBegin(batch, stripe);
        const auto width = stripeWidth(batch, stripe);
        const uint32_t source = sourceHost(host(), task.slice.peer);
        const auto slot = task.slice.slot();
        const Wave wave{base, epoch, phaseFor(group ? group : localGroup(stripe))};
        const uint32_t phase = wave.index;
        trace.foldEvent(group, 0);
        wave.wait(PlanReady, slot);
        auto cuts = ub<uint32_t>(12544, CutEntries);
        auto slots = ub<uint32_t>(10240, MaxStripeTokens);
        fence<HardEvent::S_MTE2>();
        DataCopy(cuts, gm<uint32_t>(base + WaveCuts + slot * CutEntries * 4), CutEntries);
        const auto table = source * MaxBatch + stripe * MaxStripeTokens;
        DataCopy(slots, gm<uint32_t>(base + WaveSlots + table * 4), MaxStripeTokens);
        fence<HardEvent::MTE2_S>();
        const uint32_t begin = firstToken + cuts.GetValue(part);
        const uint32_t end = firstToken + cuts.GetValue(part + 1);
        uint64_t peers[Lanes];
        for (uint32_t i = 0; i < Lanes; ++i)
            peers[i] = reinterpret_cast<uint64_t>(peerBase(host() * Lanes + i));
        auto ids = ub<uint32_t>(0, 128);
        auto weights = ub<float>(512, 128);
        auto map = ub<uint32_t>(1024, Lanes * 128);
        constexpr uint32_t rowOffset = 49152;
        static_assert(rowOffset + 2 * chunkRows * H * sizeof(bfloat16_t) <= 248 * 1024);
        auto flags = ub<uint32_t>(flagStart, foldTokens * TopK * 8);
        auto sum = ub<float>(sumStart, H + 64);
        auto* acc = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
        for (uint32_t first = begin; first < end; first += foldTokens) {
            const uint32_t stop = first + foldTokens < end ? first + foldTokens : end;
            const uint32_t entries = (stop - first) * TopK;
            auto* meta = base + Inputs + source * InputBytes + firstToken * TokenBytes;
            const uint32_t offset = first - firstToken;
            fence<HardEvent::S_MTE2>();
            DataCopy(ids, gm<uint32_t>(meta + offset * TopK * 4), entries);
            DataCopy(weights, gm<float>(meta + (width + offset) * TopK * 4), entries);
            fence<HardEvent::MTE2_S>();
            // Compact the local TopK positions once, in Golden order. The
            // offsets let each DMA bank hold as many whole tokens as fit.
            uint16_t positions[foldTokens * TopK];
            uint16_t offsets[foldTokens + 1];
            offsets[0] = 0;
            uint32_t needed = 0, hits = 0;
            for (uint32_t t = 0; t < stop - first; ++t) {
                for (uint32_t j = 0; j < TopK; ++j) {
                    const uint32_t index = t * TopK + j;
                    const uint32_t owner = ids.GetValue(index) / Experts;
                    if (owner / Lanes != host()) continue;
                    const uint32_t laneId = owner % Lanes;
                    needed |= 1U << laneId;
                    positions[hits++] = (laneId << 8) | index;
                }
                offsets[t + 1] = hits;
            }
            for (uint32_t i = 0; i < Lanes; ++i) {
                if (((needed & ~ready) >> i) & 1U)
                    RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + MapReady +
                                   (phase * Lanes + i) * Line), epoch, host() * Lanes + i);
            }
            ready |= needed;
            if constexpr (TraceWords == 256)
                if (first == begin) trace.foldEvent(group, 1);
            auto* maps = base + WaveMap + source * Lanes * MetadataStride + first * TopK * 4;
            DataCopy(map, gm<uint32_t>(maps), DataCopyParams{Lanes, static_cast<uint16_t>(entries / 8),
                     static_cast<uint16_t>(MetadataStride / 32 - entries / 8), 0});
            fence<HardEvent::MTE2_S>();
            probeWindow(flags, map, peers, positions, hits, entries, wave.bank());
            for (uint32_t slot = 0; slot < 2; ++slot) {
                SetFlag<HardEvent::V_S>(slot);
                SetFlag<HardEvent::V_MTE2>(slot);
                SetFlag<HardEvent::MTE3_V>(slot);
            }
            uint32_t inputSlot = 0, outputSlot = 0;
            static_assert(chunkRows >= TopK && 2 * chunkRows <= 32 && foldTokens * TopK <= 256);
            // When the whole window fits, issue all ready reads before
            // polling late FC2 producers. Larger windows alternate banks
            // to overlap reads with vector reduction.
            const uint32_t capacity = hits <= 2 * chunkRows ? 2 * chunkRows : chunkRows;
            for (uint32_t start = 0; start < stop - first;) {
                auto rows = ub<bfloat16_t>(rowOffset + inputSlot * chunkRows * H * 2, capacity * H);
                auto coeff = ub<float>(12288 + inputSlot * 64, capacity);
                WaitFlag<HardEvent::V_S>(inputSlot);
                WaitFlag<HardEvent::V_MTE2>(inputSlot);
                const uint32_t baseHit = offsets[start];
                uint32_t t = start + 1;
                while (t < stop - first && offsets[t + 1] <= baseHit + capacity) ++t;
                readContributions(rows, coeff, map, weights, peers, positions + baseHit,
                                  offsets[t] - baseHit, entries, wave.bank(), flags[baseHit * 8]);
                if constexpr (TraceWords == 256) {
                    if (first == begin && !start) {
                        // Only the first bank has no previous vector work
                        // to overlap. Sample it without draining later banks.
                        fence<HardEvent::MTE2_S>();
                        trace.foldEvent(group, 2);
                    }
                }
                fence<HardEvent::MTE2_V>();
                fence<HardEvent::S_V>();
                for (uint32_t i = start; i < t; ++i) {
                    const uint16_t offset = offsets[i] - baseHit, size = offsets[i + 1] - offsets[i];
                    if (!size) continue;
                    auto packet = ub<uint8_t>(36864 + outputSlot * PacketBytes, PacketBytes);
                    auto* payload = reinterpret_cast<__ubuf__ int8_t*>(packet.GetPhyAddr());
                    foldRows(reinterpret_cast<__ubuf__ bfloat16_t*>(rows.GetPhyAddr()) + offset * H,
                             reinterpret_cast<__ubuf__ float*>(coeff.GetPhyAddr()) + offset, size, acc);
                    PipeBarrier<PIPE_V>();
                    WaitFlag<HardEvent::MTE3_V>(outputSlot);
                    asc_vf_call<encode>(acc, payload);
                    fence<HardEvent::V_MTE3>();
                    const uint32_t slot = source * MaxBatch + slots.GetValue(first + i - firstToken);
                    DataCopy(gm<uint8_t>(base + HostSend + slot * PacketBytes), packet, PacketBytes);
                    SetFlag<HardEvent::MTE3_V>(outputSlot);
                    outputSlot ^= 1;
                }
                SetFlag<HardEvent::V_S>(inputSlot);
                SetFlag<HardEvent::V_MTE2>(inputSlot);
                inputSlot ^= 1;
                start = t;
            }
            for (uint32_t slot = 0; slot < 2; ++slot) {
                WaitFlag<HardEvent::V_S>(slot);
                WaitFlag<HardEvent::V_MTE2>(slot);
                WaitFlag<HardEvent::MTE3_V>(slot);
            }
            fence<HardEvent::MTE3_S>();
        }
        const uint32_t startFlag = slot * MaxFoldParts;
        wave.publish(FoldReady, startFlag + part);
        trace.foldEvent(group, 3);
        if (part != 0) return;
        const auto workers = task.workers;
        if (group) {
            // Producers own ordered, disjoint token ranges. Submit a prefix
            // as soon as its final producer is done, even for zero packets.
            const auto owner = queue(task.slice);
            uint32_t producer = 1, sent = 0;
#ifdef DEEPEP_EP64_CORE_TRACE
            uint64_t windowCounts = 0;
#endif
            for (uint32_t start = 0; start < width; start += ReturnRows) {
                const uint32_t window = start / ReturnRows;
                const bool last = start + ReturnRows >= width;
                while (producer < workers && (last || cuts.GetValue(producer) < start + ReturnRows)) {
                    wave.wait(FoldReady, startFlag + producer);
                    ++producer;
                }
                // A source can reuse its inputs after the final commit.
                // Cover readers with zero hits on this stripe as well.
                if (last && stripe + 1 == stripeCut(group))
                    for (uint32_t i = 0; i < Lanes; ++i)
                        wave.wait(MapReady, phase * Lanes + i);
                if (!window) trace.waveEvent(phase, 16);
                const uint32_t limit = cuts.GetValue(PacketOffset + window);
                owner.exchange<true>(limit - sent, window, sent);
#ifdef DEEPEP_EP64_CORE_TRACE
                trace.waveEvent(phase, 17 + window);
                if constexpr (ReturnWindows > 4)
                    windowCounts |= uint64_t(limit - sent) << (window * 8);
                else trace.waveValue(phase, 21 + window, limit - sent);
#endif
                sent = limit;
            }
#ifdef DEEPEP_EP64_CORE_TRACE
            // The QP owner is always an odd AIV. Slot 11 is used by
            // activation on even AIVs, and holds up to eight byte counts here.
            if constexpr (ReturnWindows > 4) trace.waveValue(phase, 11, windowCounts);
#endif
        } else {
            for (uint32_t i = 1; i < workers; ++i)
                wave.wait(FoldReady, startFlag + i);
        }
        wave.publish(StripeReady, slot);
    }

    // Every source lane owns a separate reader credit. Return it after the
    // final mapped BF16 read and before any subsequent replay can overwrite
    // its Down buffer or inverse row map.
    __aicore__ inline void releaseReaders() const
    {
        if (worker >= Lanes || worker == lane()) return;
        const Wave wave{base, epoch, 0};
        for (uint32_t i = 0; i < Hosts * Stripes; ++i) wave.wait(StripeReady, i);
        const auto route = localRoute(rank, 3 * Lanes + worker);
        signal(route, route.commit);
        RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + route.wait), epoch, route.peer);
    }

    __aicore__ inline void finishSources(GM_ADDR output, GM_ADDR counts) const
    {
        const Wave wave{base, epoch, 0};
        if (worker == 0) {
            for (uint32_t g = 0; g < GroupCount; ++g) wave.wait(GroupReady, g);
            auto totals = ub<uint32_t>(4096, GroupCount * 16);
            fence<HardEvent::S_MTE2>();
            DataCopy(totals, gm<uint32_t>(base + WaveCounts), GroupCount * 16);
            fence<HardEvent::MTE2_S>();
            for (uint32_t e = 0; e < 16; ++e) {
                uint32_t count = 0;
                if (e < Experts)
                    for (uint32_t g = 0; g < GroupCount; ++g) count += totals.GetValue(16 * g + e);
                totals.SetValue(e, count);
            }
            fence<HardEvent::S_MTE3>();
            DataCopy(gm<uint32_t>(counts), totals, 16);
        }
        const uint32_t stripe = worker % Stripes;
        const uint32_t firstToken = stripeBegin(batch, stripe);
        const uint32_t width = stripeBegin(batch, stripe + 1) - firstToken;
        constexpr uint32_t readers = Vectors / Stripes;
        const uint32_t begin = (worker / Stripes) * width / readers;
        const uint32_t end = (worker / Stripes + 1) * width / readers;
        const uint32_t firstWindow = begin / ReturnRows;
        wave.wait(StripeReady, stripe);
        for (uint32_t g = 1; g < Hosts; ++g) {
            const auto peer = sourceHost(host(), g);
            wave.wait(PlanReady, g * Stripes + stripe);
            for (uint32_t window = firstWindow; window <= (end - 1) / ReturnRows; ++window) {
                const auto packet = transfer(true, host(), peer, stripe, batch, 0, window);
                RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + packet.wait),
                               epoch, gatewayRank(peer, stripe));
                // Reader credits occupy slots unused by AIV1 activation.
                if (worker % 2 && window == firstWindow) trace.waveEvent(0, 7 + g);
            }
        }
        trace.mark(4);
        auto slots = ub<uint32_t>(0, Hosts * MaxStripeTokens);
        fence<HardEvent::S_MTE2>();
        DataCopy(slots, gm<uint32_t>(base + WaveReceive + stripe * MaxStripeTokens * 4),
                 DataCopyParams{Hosts, MaxStripeTokens / 8, (MaxBatch - MaxStripeTokens) / 8, 0});
        fence<HardEvent::MTE2_S>();
        // Slots are dense within a stripe even when some hosts have no
        // contribution for a given token. One DMA per contributing host
        // covers this reader's complete interval, including partial windows.
        constexpr uint32_t maxRows = (MaxStripeTokens + readers - 1) / readers;
        constexpr uint32_t zero = Hosts * MaxStripeTokens * 4;
        constexpr uint32_t start = zero + PacketBytes;
        constexpr uint32_t resultOffset = start + Hosts * maxRows * PacketBytes;
        static_assert(Hosts == 4 && resultOffset + maxRows * H * 2 <= 248 * 1024);
        auto packets = ub<uint8_t>(start, Hosts * maxRows * PacketBytes);
        auto result = ub<bfloat16_t>(resultOffset, maxRows * H);
        auto empty = ub<uint32_t>(zero, PacketBytes / 4);
        Duplicate(empty, uint32_t{0}, PacketBytes / 4);
        uint32_t locations[Hosts * maxRows];
        for (uint32_t h = 0; h < Hosts; ++h) {
            uint32_t first = InvalidSlot, count = 0;
            for (uint32_t t = begin; t < end; ++t) {
                const uint32_t slot = slots.GetValue(h * MaxStripeTokens + t);
                uint32_t address = zero;
                if (slot != InvalidSlot) {
                    if (!count) first = slot;
                    address = start + (h * maxRows + count++) * PacketBytes;
                }
                locations[(t - begin) * Hosts + h] = address;
            }
            if (count) {
                const uint32_t offset = h == host() ? HostSend : HostInbox;
                auto* src = base + offset + (h * MaxBatch + first) * PacketBytes;
                DataCopy(packets[h * maxRows * PacketBytes], gm<uint8_t>(src), count * PacketBytes);
            }
        }
        fence<HardEvent::MTE2_V>();
        PipeBarrier<PIPE_V>();
        for (uint32_t t = 0; t < end - begin; ++t) {
            const auto* ptr = locations + t * Hosts;
            asc_vf_call<decodeRanges>(reinterpret_cast<__ubuf__ int8_t*>(ptr[0]),
                                      reinterpret_cast<__ubuf__ int8_t*>(ptr[1]),
                                      reinterpret_cast<__ubuf__ int8_t*>(ptr[2]),
                                      reinterpret_cast<__ubuf__ int8_t*>(ptr[3]),
                                      reinterpret_cast<__ubuf__ bfloat16_t*>(result.GetPhyAddr()) + t * H);
        }
        fence<HardEvent::V_MTE3>();
        DataCopy(gm<bfloat16_t>(output + (firstToken + begin) * H * 2), result, (end - begin) * H);
        fence<HardEvent::MTE3_S>();
        trace.mark(5);
        if (worker % 2 && worker / 2 < RemoteHosts * Stripes)
            queue(remoteSlice(worker / 2)).retire();
        trace.mark(6);
        releaseReaders();
        fence<HardEvent::MTE3_S>();
        trace.mark(7);
    }

    // A decoder reads one compact stripe at a time. Remote commits
    // cover both payloads and zero-packet responses.
    __aicore__ inline void waitReturnStripe(uint32_t token) const
    {
        const uint32_t stripe = token / stripeTokens(batch);
        Wave{base, epoch, 0}.wait(PlanReady, stripe);
        for (uint32_t source = 0; source < Hosts; ++source) {
            if (source == host()) continue;
            const auto packet = transfer(true, host(), source, stripe, batch, 0);
            RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + packet.wait),
                           epoch, source * Lanes + lane());
        }
    }

    __aicore__ inline void combine(GM_ADDR output, uint32_t packetCount) const
    {
        auto routes = ub<uint32_t>(RoutesUB, MaxSlots);
        auto coeff = ub<float>(WeightsUB, MaxSlots);
        auto sum = ub<float>(8192, H + 64);
        auto value = ub<bfloat16_t>(32768, TopK * H);
        auto packet = ub<uint8_t>(98304, TopK * PacketBytes);
        auto* payload = reinterpret_cast<__ubuf__ int8_t*>(packet.GetPhyAddr());
        auto* acc = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
        uint32_t i = 0;
        while (i < used) {
            const uint32_t row = routes.GetValue(i) >> RowShift;
            const uint32_t key = routes.GetValue(i) & ((1U << RowShift) - 1);
            const uint32_t source = key >> SlotBits;
            const uint32_t slot = source / Lanes * MaxSlots + key % MaxSlots;
            const uint32_t first = i;
            do {
                const uint32_t inputRow = routes.GetValue(i) >> RowShift;
                if constexpr (Replica) {
                    Wave{base, epoch, 0}.wait(RowReady, inputRow / SectorRows);
                    fence<HardEvent::S_MTE2>();
                }
                DataCopy(value[(i - first) * H], gm<bfloat16_t>(base + Down + inputRow * H * 2), H);
                ++i;
            } while (i < used && (routes.GetValue(i) & ((1U << RowShift) - 1)) == key);
            fence<HardEvent::MTE2_V>();
            foldRows(reinterpret_cast<__ubuf__ bfloat16_t*>(value.GetPhyAddr()),
                     reinterpret_cast<__ubuf__ float*>(coeff.GetPhyAddr()) + first,
                     static_cast<uint16_t>(i - first), acc);
            fence<HardEvent::V_MTE2>();
            PipeBarrier<PIPE_V>();
            asc_vf_call<encode>(acc, payload);
            fence<HardEvent::V_MTE3>();
            const uint32_t send = Send + row * PacketBytes;
            DataCopy(gm<uint8_t>(base + send), packet, PacketBytes);
            fence<HardEvent::MTE3_S>();
            fence<HardEvent::MTE3_MTE2>();
            fence<HardEvent::MTE3_V>();
            returnRow(localRoute(rank, source), Returned + slot * PacketBytes, send);
        }
        trace.mark(13);
        finishReturns();
        trace.mark(14);
        exchange<true>(packetCount);
        trace.mark(15);
        if constexpr (Replica) {
            if (worker < batch) waitReturnStripe(worker);
        } else {
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
        }
        trace.mark(16);
        auto order = ub<uint32_t>(0, TopK);
        for (uint32_t t = worker; t < batch; t += Vectors) {
            if (Replica && t != worker) waitReturnStripe(t);
            fence<HardEvent::S_MTE2>();
            DataCopy(order, gm<uint32_t>(base + FoldPlan + t * TopK * 4), TopK);
            fence<HardEvent::MTE2_S>();
            uint16_t packets = 0;
            for (uint32_t j = 0; j < TopK; ++j) {
                const uint32_t key = order.GetValue(j);
                if (key == InvalidSlot) break;
                const uint32_t ownerHost = (key >> SlotBits) / Lanes;
                const uint32_t slot = ownerHost * MaxSlots + key % MaxSlots;
                const uint32_t start = ownerHost == host() ? Returned : Inbox;
                DataCopy(packet[j * PacketBytes], gm<uint8_t>(base + start + slot * PacketBytes), PacketBytes);
                ++packets;
            }
            fence<HardEvent::MTE2_V>();
            asc_vf_call<decodeFold>(payload, packets, reinterpret_cast<__ubuf__ bfloat16_t*>(value.GetPhyAddr()));
            fence<HardEvent::V_MTE2>();
            fence<HardEvent::V_MTE3>();
            DataCopy(gm<bfloat16_t>(output + t * H * 2), value, H);
            fence<HardEvent::MTE3_V>();
        }
    }
};
#endif

__aicore__ inline void rendezvous()
{
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
}

__aicore__ inline void run(GM_ADDR base, GM_ADDR x, GM_ADDR xScale, GM_ADDR ids, GM_ADDR weights,
                           GM_ADDR w1, GM_ADDR meta1, GM_ADDR w2, GM_ADDR meta2, GM_ADDR output,
                           GM_ADDR counts, uint32_t rank, uint32_t batch, uint32_t epoch, float clamp, uint64_t ffts)
{
    InitSocState();
    util_set_ffts_config(ffts);
    StageTrace trace{};
#ifdef DEEPEP_EP64_TRACE
    uint32_t core = GetBlockIdx();
#ifdef __DAV_C310_CUBE__
    core += Vectors;
#endif
    trace.row = reinterpret_cast<__gm__ uint64_t*>(counts + 64) + core * TraceWords;
    trace.mark(0);
#endif
#ifdef __DAV_C310_VEC__
    if constexpr (Replica) {
        // Each AIV owns one persistent generation line. Reading the prior
        // generation cannot race a different AIV publishing the new one.
        auto* credit = reinterpret_cast<__gm__ uint32_t*>(base + PackReady + GetBlockIdx() * Line);
        epoch = asc_load_dev(credit) + 1;
        if (!epoch) trap();
        if constexpr (!HostFold) {
            WriteGmBypassDCache(credit, epoch);
            trace.event(22);
            trace.event(23);
            trace.event(37);
            trace.event(44);
        }
    }
    Router router{{base, rank, batch, epoch, static_cast<uint32_t>(GetBlockIdx()), trace}};
    router.publish(x, xScale, ids, weights);
    if constexpr (!HostFold) router.dispatch(counts);
#endif
    if constexpr (HostFold) {
#ifdef __DAV_C310_CUBE__
        // Obtain the replay generation from the paired producer after
        // Sequence was written. The cube does not join a grid barrier.
        asc_sync_intra_wait(PIPE_FIX, LaunchCredit);
        SetFlag<HardEvent::FIX_S>(0);
        WaitFlag<HardEvent::FIX_S>(0);
        epoch = asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(base + Sequence));
#ifdef DEEPEP_EP64_CORE_TRACE
        // The first eight cube headers carry the stripe XOR masks.
        if (GetBlockIdx() < Stripes) trace.counter(8, gatewayLane(0, GetBlockIdx()));
#endif
        for (uint32_t index = 0; index < DownPhases; ++index) {
            const Wave wave{base, epoch, index};
            const auto row = wave.bank() * WaveRows;
            auto* input = base + WaveInput + row * PayloadBytes;
            trace.waveEvent(index, 0);
            groupedGemm<H, 2 * I>(input, input + CodeBytes, w1, meta1, nullptr,
                                  batch, nullptr, trace, wave);
            trace.waveEvent(index, 3);
            groupedGemm<I, H>(base + WaveHidden + row * I / 2, base + WaveScale + row * I / ScaleGroup,
                              w2, meta2, base + WaveDown + row * H * 2, batch, nullptr, trace, wave);
            trace.waveEvent(index, 5);
        }
#elif defined(__DAV_C310_VEC__)
        if (router.worker % 2) router.sendInput(false);
        trace.mark(2);
#ifdef DEEPEP_EP64_CORE_TRACE
        trace.counter(8, 0x45503634);
        trace.counter(9, DownPhases);
        trace.counter(10, batch);
        trace.counter(11, ReturnRows);
#endif
        if (router.worker % 2 == 0) {
            asc_sync_intra_arrive(PIPE_MTE3, LaunchCredit);
            router.gatherSource(0);
            router.planSource(0);
            for (uint32_t index = 0; index < DownPhases; ++index) {
                if (index) router.announceMaps(index);
                router.activate(clamp, nullptr, {base, epoch, index});
            }
        } else {
            router.gatherSource(1);
            router.sendInput(true);
            router.planSource(1);
            router.announceMaps(0);
            // Keep one input group ahead of combine. Non-owners can
            // start the next GET as soon as their previous fold is
            // visible, while QP owners drain the committed windows.
            for (uint32_t group = 2; group <= DownPhases; ++group) {
                if (group > 2) {
                    uint32_t ready = 0;
                    router.foldSource(group - 2, ready);
                }
                if (group != 3 || router.worker / 2 >= FirstOwners) {
                    router.gatherSource(group);
                    router.planSource(group);
                }
            }
        }
        uint32_t previousReady = 0, lastReady = 0, localReady = 0;
        router.foldSource(DownPhases - 1, previousReady);
        router.foldSource(DownPhases, lastReady);
        router.foldSource(0, localReady);
        trace.mark(3);
        router.finishSources(output, counts);
#endif
        return;
    }
    trace.event(38);
    rendezvous();
    trace.mark(8);
#ifdef __DAV_C310_CUBE__
    if constexpr (Replica) epoch = asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(base + Sequence));
#endif
    const Wave direct{base, epoch, 0};
    if constexpr (Replica) trace.event(36);
#ifdef __DAV_C310_CUBE__
    constexpr auto scales = Replica ? Dispatch + CodeBytes : DispatchScale;
    groupedGemm<H, 2 * I>(base + Dispatch, base + scales, w1, meta1, nullptr, batch, counts, trace, direct);
#elif defined(__DAV_C310_VEC__)
    router.activate(clamp, counts, direct);
#endif
    trace.mark(9);
    if constexpr (!Replica) rendezvous();
    trace.mark(10);
#ifdef __DAV_C310_CUBE__
    groupedGemm<I, H>(base + Hidden, base + HiddenScale, w2, meta2, base + Down, batch, counts, trace, direct);
#elif defined(__DAV_C310_VEC__)
    const uint32_t packetCount = router.planReturns();
#endif
    trace.mark(11);
    if constexpr (!Replica) rendezvous();
    trace.mark(12);
#ifdef __DAV_C310_VEC__
    router.combine(output, packetCount);
    trace.mark(21);
    if constexpr (Replica) router.retire();
#endif
    PipeBarrier<PIPE_ALL>();
    trace.mark(17);
}
}  // namespace MegaMoeImpl::EP64
