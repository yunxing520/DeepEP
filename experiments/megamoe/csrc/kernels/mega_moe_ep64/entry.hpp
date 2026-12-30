#pragma once

#include "kernel_operator.h"
#include <c_api/asc_simd.h>
#include <c_api/scalar_compute/scalar_load.h>
#include "transport.hpp"

namespace MegaMoeImpl::EP64 {
// Visit the same compact M tiles on the producer and on the two consumers.
// The cursor advances monotonically, including past slots with no hits.
template<bool First, uint32_t TileRows>
struct ProjectionCursor {
    __gm__ uint32_t* counts;
    uint32_t batch;
    uint32_t expert = 0, firstJob = 0, firstRow = 0;

    __aicore__ inline bool next(uint32_t job, ProjectionJob& block)
    {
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
                return true;
            }
            firstJob += jobs;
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
__simd_vf__ inline void rankPrefixes(__ubuf__ uint32_t* histogram, __ubuf__ uint32_t* result, uint32_t worker)
{
    using namespace AscendC::Reg;
    auto full = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<int32_t> source;
    Arange(source, 0);
    RegTensor<uint32_t> offsets, values, sum, prefix, zero;
    Muls(offsets, reinterpret_cast<RegTensor<uint32_t>&>(source), 16U, full);
    Duplicate(zero, 0U);
    MaskReg before, beforeSecond;
    Compares<uint32_t, AscendC::CMPMODE::LT>(before, offsets, worker * 16, full);
    Compares<uint32_t, AscendC::CMPMODE::LT>(beforeSecond, offsets, (worker + Vectors) * 16, full);
    UnalignRegForStore stream;
    for (uint16_t e = 0; e < Experts; ++e) {
        Gather(values, histogram + e, offsets, full);
        Reduce<ReduceType::SUM>(sum, values, full);
        StoreUnAlign<uint32_t, PostLiteral::POST_MODE_UPDATE>(result, sum, stream, 1U);
        Select(prefix, values, zero, before);
        Reduce<ReduceType::SUM>(sum, prefix, full);
        StoreUnAlign<uint32_t, PostLiteral::POST_MODE_UPDATE>(result, sum, stream, 1U);
        Select(prefix, values, zero, beforeSecond);
        Reduce<ReduceType::SUM>(sum, prefix, full);
        StoreUnAlign<uint32_t, PostLiteral::POST_MODE_UPDATE>(result, sum, stream, 1U);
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
            fetch(route, route.metadata, route.input + batch * (TokenBytes - RouteBytes), batch * RouteBytes);
        }
        for (uint32_t source = worker; source < World; source += Vectors) {
            const auto route = localRoute(rank, source);
            fence<HardEvent::S_MTE2>();
            trace.event(39 + 2 * (source / Vectors));
            drain(route);
            trace.event(40 + 2 * (source / Vectors));
            DataCopy(ids, gm<uint32_t>(base + route.metadata), batch * TopK);
            DataCopy(weights, gm<float>(base + route.metadata + batch * TopK * 4), batch * TopK);
            fence<HardEvent::MTE2_S>();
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
        PipeBarrier<PIPE_ALL>();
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
                                      reinterpret_cast<__ubuf__ uint32_t*>(prefixTable.GetPhyAddr()), worker);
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
        }
        return counts[host()];
    }

    __aicore__ inline void activate(float clamp, GM_ADDR counts) const
    {
        const uint32_t subBlock = worker % 2;
        const uint32_t empty = subBlock * SecondAiv | PairEmpty;
        if (HostFold && subBlock) return;
        auto hidden = ub<bfloat16_t>(8192, QuantRows * Rotation);
        Activation::GatedActivationTileContext<bfloat16_t> tile{};
        tile.output = reinterpret_cast<__ubuf__ bfloat16_t*>(hidden.GetPhyAddr());
        tile.inputRowStrideElements = PairStride;
        tile.outputRowStrideElements = Rotation;
        tile.fullVectorLoopCount = Rotation / 64;
        asc_sync_intra_arrive(PIPE_MTE3, empty);
        if constexpr (HostFold) asc_sync_intra_arrive(PIPE_MTE3, PairEmpty + 1);
        constexpr uint32_t workers = HostFold ? Cubes : Vectors;
        ProjectionCursor<true, PairRows> cursor{reinterpret_cast<__gm__ uint32_t*>(counts), batch};
        ProjectionJob block;
        uint64_t active = 0, rows = 0;
        for (uint32_t job = worker / 2 + subBlock * Cubes; cursor.next(job, block); job += workers) {
            trace.event(pairTraceSlot(job / workers));
            const uint32_t slot = HostFold ? (job / workers) % 2 : 0;
            auto src = ub<bfloat16_t>(PairUB + slot * PairBytes, PairRows * PairStride);
            asc_sync_intra_wait(PIPE_MTE2, PairFull + slot);
#ifdef DEEPEP_EP64_CORE_TRACE
            fence<HardEvent::MTE2_S>();
            trace.event(pairTraceSlot(job / workers) + 1);
#endif
            fence<HardEvent::MTE2_V>();
#ifdef DEEPEP_EP64_TRACE
            const auto startCycle = GetSystemCycle();
#endif
            for (uint32_t start = 0; start < block.count; start += QuantRows) {
                const uint32_t left = block.count - start;
                tile.rowLoopCount = left < QuantRows ? left : QuantRows;
                tile.gate = reinterpret_cast<__ubuf__ bfloat16_t*>(src.GetPhyAddr()) + start * PairStride;
                tile.up = tile.gate + Rotation;
                Activation::RunSwiGLU<bfloat16_t, false, false>(tile, {clamp});
                if (left <= QuantRows) {
                    // Only the private hidden scratch is needed for the last FWHT.
                    fence<HardEvent::V_MTE3>();
                    asc_sync_intra_arrive(PIPE_MTE3, empty + slot);
                }
                PipeBarrier<PIPE_V>();
                const uint32_t offset = (block.row + start) * I + block.col;
                rotateQuantH256(hidden, tile.rowLoopCount, base + Hidden + offset / 2,
                                base + HiddenScale + offset / ScaleGroup);
            }
#ifdef DEEPEP_EP64_TRACE
            active += GetSystemCycle() - startCycle;
            rows += block.count;
            trace.event(pairTraceSlot(job / workers) + 2);
#endif
        }
        trace.counter(19, active);
        trace.counter(20, rows);
    }

    // All 56 AIVs gather W1. During its FC1 the 28 odd AIVs gather W2.
    // A slice of 64/28 sources can touch four consecutive segments.
    __aicore__ inline void dispatchWave(uint32_t wave) const
    {
        const StageTrace marks = wave ? trace.nextWave() : trace;
        const uint32_t workers = wave ? Cubes : Vectors;
        const uint32_t destination = wave ? SecondDispatch : Dispatch;
        const uint32_t half = batch / 2;
        const uint32_t first = worker * World * half / workers;
        const uint32_t end = (worker + 1) * World * half / workers;
        const uint32_t length = end - first;
        constexpr uint32_t entries = 5120;
        static_assert(((World * MaxBatch / 2 + Cubes - 1) / Cubes) * TopK <= entries);
        static_assert(67584 + 64 * PayloadBytes <= 248 * 1024);
        auto ids = ub<uint32_t>(0, entries);
        auto hits = ub<int32_t>(20480, entries);
        auto size = ub<int32_t>(40960, 8);
        auto hist = ub<uint32_t>(41472, World * 16);
        auto prefixes = ub<uint32_t>(45568, 64);
        auto index = ub<uint32_t>(46080, entries);
        auto stage = ub<uint8_t>(67584, 64 * PayloadBytes);
        uint64_t inputs[4] = {}, maps[4] = {};
        uint32_t spans[5] = {}, segments = 0;
        for (uint32_t start = first; start < end;) {
            const uint32_t remote = start / (half * Lanes);
            const uint32_t peer = host() * Lanes + start / half % Lanes;
            const uint32_t t = start % half;
            const uint32_t rows = half - t < end - start ? half - t : end - start;
            auto* peerPtr = peerBase(peer);
            auto* src = peerPtr + Inputs + remote * InputBytes + wave * half * TokenBytes;
            inputs[segments] = reinterpret_cast<uint64_t>(src + t * PayloadBytes);
            maps[segments] = reinterpret_cast<uint64_t>(peerPtr + Metadata +
                (remote * Lanes + lane()) * MetadataStride + (wave * half + t) * TopK * 4);
            DataCopy(ids[(start - first) * TopK], gm<uint32_t>(src + half * PayloadBytes + t * TopK * 4), rows * TopK);
            start += rows;
            spans[++segments] = start - first;
        }
        fence<HardEvent::MTE2_V>();
        asc_vf_call<compactRoutes>(reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()),
                                   reinterpret_cast<__ubuf__ int32_t*>(hits.GetPhyAddr()),
                                   reinterpret_cast<__ubuf__ int32_t*>(size.GetPhyAddr()), length * TopK, rank * Experts);
        fence<HardEvent::V_S>();
        for (uint32_t i = 0; i < 16; ++i) hist.SetValue(i, 0);
        const uint32_t n = size.GetValue(0);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t j = hits.GetValue(i);
            const uint32_t e = ids.GetValue(j) % Experts;
            hist.SetValue(e, hist.GetValue(e) + 1);
        }
        fence<HardEvent::S_MTE3>();
        DataCopy(gm<uint32_t>(base + Histogram + worker * 64), hist, 16);
        PipeBarrier<PIPE_ALL>();
        marks.mark(4);
        if (wave) {
            // SyncAll would also wait for the SwiGLU workers. Publish each
            // completed histogram on a separate generation-tagged line.
            auto* ready = base + HistogramReady;
            WriteGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(ready + worker * Line), epoch);
            for (uint32_t i = 0; i < Cubes; ++i)
                RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(ready + i * Line), epoch, rank);
        } else {
            SyncAll<true>();
        }
        marks.event(29);
        DataCopy(hist, gm<uint32_t>(base + Histogram), workers * 16);
        fence<HardEvent::MTE2_S>();
        for (uint32_t i = workers * 16; i < World * 16; ++i) hist.SetValue(i, 0);
        fence<HardEvent::S_V>();
        asc_vf_call<rankPrefixes>(reinterpret_cast<__ubuf__ uint32_t*>(hist.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ uint32_t*>(prefixes.GetPhyAddr()), worker);
        fence<HardEvent::V_S>();
        uint32_t baseRow = 0;
        for (uint32_t e = 0; e < Experts; ++e) {
            const uint32_t rows = prefixes.GetValue(e * 3);
            hist.SetValue(e, rows);
            hist.SetValue(16 + e, baseRow + prefixes.GetValue(e * 3 + 1));
            baseRow += (rows + 15) / 16 * 16;
        }
        if (baseRow > Rows) trap();
        if (worker == 0) {
            fence<HardEvent::S_MTE3>();
            DataCopy(gm<uint32_t>(base + WaveCounts + wave * 64), hist, 16);
        }
        marks.mark(5);
        for (uint32_t start = 0; start < n; start += 64) {
            const uint32_t count = n - start < 64 ? n - start : 64;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t j = hits.GetValue(start + i);
                const uint32_t e = ids.GetValue(j) % Experts;
                const uint32_t row = hist.GetValue(16 + e);
                hist.SetValue(16 + e, row + 1);
                index.SetValue(j, row);
                const uint32_t t = j / TopK;
                uint32_t segment = 0;
                while (t >= spans[segment + 1]) ++segment;
                auto* src = reinterpret_cast<GM_ADDR>(inputs[segment]) + (t - spans[segment]) * PayloadBytes;
                DataCopy(stage[i * PayloadBytes], gm<uint8_t>(src), PayloadBytes);
            }
            fence<HardEvent::MTE2_MTE3>();
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t row = index.GetValue(hits.GetValue(start + i));
                DataCopy(gm<uint8_t>(base + destination + row * PayloadBytes), stage[i * PayloadBytes], PayloadBytes);
            }
            fence<HardEvent::MTE3_MTE2>();
        }
        marks.mark(6);
        // Only the expert that owns a particular TopK position will be
        // queried. Publish the inverse row map while FC2 is still pending.
        fence<HardEvent::S_MTE3>();
        for (uint32_t i = 0; i < segments; ++i) {
            DataCopy(gm<uint32_t>(reinterpret_cast<GM_ADDR>(maps[i])), index[spans[i] * TopK],
                     (spans[i + 1] - spans[i]) * TopK);
        }
        PipeBarrier<PIPE_ALL>();
        marks.event(30);
        marks.mark(7);
        marks.counter(18, n);
    }

    // Both endpoints see the same TopK list. Compute the same dense
    // per-stripe position locally, without exchanging lengths or offsets.
    __aicore__ inline uint32_t planWave(uint32_t wave) const
    {
        const uint32_t group = worker / Stripes;
        const uint32_t stripe = worker % Stripes;
        if (stripe / (Stripes / 2) != wave) return 0;
        const bool incoming = group >= Hosts;
        const uint32_t peer = incoming ? (group - Hosts + 1 + host()) % Hosts : group;
        const uint32_t source = incoming ? host() : peer;
        const uint32_t dest = incoming ? peer : host();
        const uint32_t half = batch / 2;
        const uint32_t length = stripeTokens(batch);
        const uint32_t first = stripe * length;
        const uint32_t start = first - wave * half;
        const uint32_t offset = (peer * MaxBatch + first) * sizeof(uint32_t);
        auto ids = ub<uint32_t>(8192, MaxBatch);
        auto slots = ub<uint32_t>(12288, MaxBatch / Stripes);
        auto* meta = base + Inputs + source * InputBytes + wave * half * TokenBytes + half * PayloadBytes;
        DataCopy(ids, gm<uint32_t>(meta + start * TopK * 4), length * TopK);
        fence<HardEvent::MTE2_S>();
        uint32_t count = 0;
        for (uint32_t t = 0; t < length; ++t) {
            uint32_t hit = 0;
            for (uint32_t j = 0; j < TopK; ++j)
                hit |= ids.GetValue(t * TopK + j) - dest * Lanes * Experts < Lanes * Experts;
            slots.SetValue(t, hit ? first + count : InvalidSlot);
            count += hit;
        }
        fence<HardEvent::S_MTE3>();
        DataCopy(gm<uint32_t>(base + (incoming ? ReceivePlan : FoldPlan) + offset), slots, length);
        if (peer == host()) DataCopy(gm<uint32_t>(base + ReceivePlan + offset), slots, length);
#ifdef DEEPEP_EP64_CORE_TRACE
        if (!incoming && peer != host()) trace.counter(99, count);
#endif
        return count;
    }

    __aicore__ inline void foldWave(uint32_t wave, uint32_t packets) const
    {
        trace.event(36);
        SyncAll<true>();
        trace.event(37);
        if (worker < Lanes && worker != lane()) {
            const auto route = localRoute(rank, worker + wave * Lanes);
            signal(route, route.commit);
            RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + route.wait), epoch, route.peer);
        }
        trace.event(32);
        SyncAll<true>();
        trace.mark(13);
        foldPeers(wave, packets, 1, wave == 0 ? Hosts - 2 : Hosts);
    }

    __aicore__ inline void foldPeers(uint32_t wave, uint32_t packets, uint32_t beginPart,
                                     uint32_t endPart, bool background = false) const
    {
        const uint32_t rowBase = wave ? SecondDown : Down;
        uint64_t peers[Lanes];
        for (uint32_t i = 0; i < Lanes; ++i) peers[i] = reinterpret_cast<uint64_t>(peerBase(host() * Lanes + i) + rowBase);
        const uint32_t half = batch / 2;
        const uint32_t workers = background ? Cubes : Vectors;
        const uint32_t indexInGroup = background ? worker / 2 : worker;
        const uint32_t first = half * indexInGroup / workers;
        const uint32_t end = half * (indexInGroup + 1) / workers;
        const uint32_t entries = (end - first) * TopK;
        auto ids = ub<uint32_t>(0, 128);
        auto weights = ub<float>(512, 128);
        auto map = ub<uint32_t>(1024, Lanes * 128);
        auto slots = ub<uint32_t>(10240, MaxBatch);
        // Independent ping-pong slots for the MTE2 -> vector and vector
        // -> MTE3 edges. Only the consumer of a reused slot has to wait.
        constexpr uint32_t chunkRows = 12;
        constexpr uint32_t rowOffset = 49152;
        static_assert(rowOffset + 2 * chunkRows * H * sizeof(bfloat16_t) <= 248 * 1024);
        auto sum = ub<float>(16384, H + 64);
        auto* acc = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
        for (uint32_t part = beginPart; part <= endPart; ++part) {
            const uint32_t source = (host() + part) % Hosts;
            auto* meta = base + Inputs + source * InputBytes + wave * half * TokenBytes + half * PayloadBytes;
            fence<HardEvent::S_MTE2>();
            DataCopy(ids, gm<uint32_t>(meta + first * TopK * 4), entries);
            DataCopy(weights, gm<float>(meta + (half + first) * TopK * 4), entries);
            DataCopy(slots, gm<uint32_t>(base + FoldPlan + (source * MaxBatch + wave * half) * 4), half);
            auto* maps = base + Metadata + source * Lanes * MetadataStride + (wave * half + first) * TopK * 4;
            DataCopy(map, gm<uint32_t>(maps), DataCopyParams{Lanes, static_cast<uint16_t>(entries / 8),
                     static_cast<uint16_t>(MetadataStride / 32 - entries / 8), 0});
            fence<HardEvent::MTE2_S>();
            for (uint32_t slot = 0; slot < 2; ++slot) {
                SetFlag<HardEvent::V_S>(slot);
                SetFlag<HardEvent::V_MTE2>(slot);
                SetFlag<HardEvent::MTE3_V>(slot);
            }
            uint32_t inputSlot = 0, outputSlot = 0;
            for (uint32_t start = first; start < end;) {
                auto rows = ub<bfloat16_t>(rowOffset + inputSlot * chunkRows * H * 2, chunkRows * H);
                auto coeff = ub<float>(12288 + inputSlot * 64, chunkRows);
                WaitFlag<HardEvent::V_S>(inputSlot);
                WaitFlag<HardEvent::V_MTE2>(inputSlot);
                uint32_t t = start, count = 0;
                uint16_t offsets[1 + (MaxBatch / 2 + Cubes - 1) / Cubes] = {};
                while (t < end && count <= chunkRows - TopK) {
                    for (uint32_t j = 0; j < TopK; ++j) {
                        const uint32_t index = (t - first) * TopK + j;
                        const uint32_t owner = ids.GetValue(index) / Experts;
                        if (owner / Lanes != host()) continue;
                        const uint32_t laneId = owner % Lanes;
                        const uint32_t row = map.GetValue(laneId * entries + index);
                        auto* src = reinterpret_cast<GM_ADDR>(peers[laneId]) + row * H * 2;
                        DataCopy(rows[count * H], gm<bfloat16_t>(src), H);
                        coeff.SetValue(count++, weights.GetValue(index));
                    }
                    ++t;
                    offsets[t - start] = count;
                }
                fence<HardEvent::MTE2_V>();
                fence<HardEvent::S_V>();
                for (uint32_t i = 0; i < t - start; ++i) {
                    const uint16_t offset = offsets[i], size = offsets[i + 1] - offset;
                    if (!size) continue;
                    auto packet = ub<uint8_t>(36864 + outputSlot * PacketBytes, PacketBytes);
                    auto* payload = reinterpret_cast<__ubuf__ int8_t*>(packet.GetPhyAddr());
                    asc_vf_call<foldPeak>(reinterpret_cast<__ubuf__ bfloat16_t*>(rows.GetPhyAddr()) + offset * H,
                                          reinterpret_cast<__ubuf__ float*>(coeff.GetPhyAddr()) + offset, size, acc);
                    PipeBarrier<PIPE_V>();
                    WaitFlag<HardEvent::MTE3_V>(outputSlot);
                    asc_vf_call<encode>(acc, payload);
                    fence<HardEvent::V_MTE3>();
                    const uint32_t slot = source * MaxBatch + slots.GetValue(start + i);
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
            // Each peer has a distinct HostSend region. The first transfer
            // can run while the next peer's weighted sum is being formed.
            if (!background && part < Hosts) {
                PipeBarrier<PIPE_ALL>();
                trace.event(100 + 3 * (part - 1));
                SyncAll<true>();
                trace.event(101 + 3 * (part - 1));
                if (worker / Stripes == source) exchange<true>(packets, wave);
                trace.event(102 + 3 * (part - 1));
            }
            if (!background && part == (wave ? Hosts - 1 : Hosts - 2)) {
                trace.event(34);
                trace.mark(14);
                trace.event(43);
            }
        }
        PipeBarrier<PIPE_ALL>();
        if (beginPart == 1) trace.event(47);
    }

    __aicore__ inline void finishWaves(GM_ADDR output, GM_ADDR counts) const
    {
        if (worker == 0) {
            auto totals = ub<uint32_t>(4096, 32);
            DataCopy(totals, gm<uint32_t>(base + WaveCounts), 32);
            fence<HardEvent::MTE2_S>();
            for (uint32_t e = 0; e < 16; ++e)
                totals.SetValue(e, e < Experts ? totals.GetValue(e) + totals.GetValue(16 + e) : 0);
            fence<HardEvent::S_MTE3>();
            DataCopy(gm<uint32_t>(counts), totals, 16);
        }
        const uint32_t remote = worker / Stripes;
        if (remote < Hosts && remote != host()) {
            const uint32_t stripe = worker % Stripes;
            auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(1024);
            const auto packet = transfer(true, host(), remote, stripe, batch, 0);
            RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(base + packet.wait),
                           epoch, remote * Lanes + lane(), scratch, stripe + 1);
        }
        trace.mark(15);
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        trace.mark(16);
        auto slots = ub<uint32_t>(8192, Hosts * MaxBatch);
        DataCopy(slots, gm<uint32_t>(base + ReceivePlan), Hosts * MaxBatch);
        fence<HardEvent::MTE2_S>();
        auto packets = ub<uint8_t>(32768, Hosts * PacketBytes);
        auto result = ub<bfloat16_t>(65536, H);
        for (uint32_t t = worker; t < batch; t += Vectors) {
            uint16_t present = 0;
            for (uint32_t h = 0; h < Hosts; ++h) {
                const uint32_t slot = slots.GetValue(h * MaxBatch + t);
                if (slot == InvalidSlot) continue;
                const uint32_t offset = h == host() ? HostSend : HostInbox;
                auto* src = base + offset + (h * MaxBatch + slot) * PacketBytes;
                DataCopy(packets[present * PacketBytes], gm<uint8_t>(src), PacketBytes);
                ++present;
            }
            fence<HardEvent::MTE2_V>();
            asc_vf_call<decodeFold>(reinterpret_cast<__ubuf__ int8_t*>(packets.GetPhyAddr()), present,
                                    reinterpret_cast<__ubuf__ bfloat16_t*>(result.GetPhyAddr()));
            fence<HardEvent::V_MTE2>();
            fence<HardEvent::V_MTE3>();
            DataCopy(gm<bfloat16_t>(output + t * H * 2), result, H);
            fence<HardEvent::MTE3_V>();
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
                DataCopy(value[(i - first) * H], gm<bfloat16_t>(base + Down + inputRow * H * 2), H);
                ++i;
            } while (i < used && (routes.GetValue(i) & ((1U << RowShift) - 1)) == key);
            fence<HardEvent::MTE2_V>();
            asc_vf_call<foldPeak>(reinterpret_cast<__ubuf__ bfloat16_t*>(value.GetPhyAddr()),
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
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        trace.mark(16);
        auto order = ub<uint32_t>(0, TopK);
        for (uint32_t t = worker; t < batch; t += Vectors) {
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
        // A captured graph replays the same launch arguments. Advance the
        // generation on device, before publish overwrites the previous value.
        epoch = asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(base + Sequence)) + 1;
        if (!epoch) trap();
        trace.event(22);
        SyncAll<true>();
        trace.event(23);
    }
    Router router{{base, rank, batch, epoch, static_cast<uint32_t>(GetBlockIdx()), trace}};
    router.publish(x, xScale, ids, weights);
    if constexpr (HostFold) {
        router.dispatchWave(0);
        router.finishInputs();
        trace.event(44);
    } else {
        router.dispatch(counts);
    }
#endif
    if constexpr (HostFold) {
        // AIV1 overlaps the W2 gather with W1 FC1 and the last W1
        // remote fold with W2 FC1. W2 FC2 covers the local W1 fold.
#ifdef __DAV_C310_VEC__
        uint32_t pendingPackets = 0;
#endif
        for (uint32_t wave = 0; wave < 2; ++wave) {
            if (wave) {
                trace = trace.nextWave();
#ifdef __DAV_C310_VEC__
                router.trace = trace;
#endif
            }
            auto* sizes = base + WaveCounts + wave * 64;
            trace.event(38);
            rendezvous();
            trace.mark(8);
#ifdef __DAV_C310_CUBE__
            auto* input = base + (wave ? SecondDispatch : Dispatch);
            groupedGemm<H, 2 * I>(input, input + CodeBytes,
                                  w1, meta1, nullptr, batch, sizes, trace);
#elif defined(__DAV_C310_VEC__)
            router.activate(clamp, sizes);
            if (wave == 1 && router.worker % 2) {
                trace.event(41);
                router.foldPeers(0, 0, Hosts - 1, Hosts - 1, true);
                trace.event(42);
            }
            if (!wave && router.worker % 2) {
                Router background = router;
                background.worker /= 2;
                background.dispatchWave(1);
            }
#endif
            trace.mark(9);
            rendezvous();
            trace.mark(10);
#ifdef __DAV_C310_CUBE__
            groupedGemm<I, H>(base + Hidden, base + HiddenScale, w2, meta2,
                              base + (wave ? SecondDown : Down), batch, sizes, trace);
#elif defined(__DAV_C310_VEC__)
            // After the FC1 rendezvous, the usual QP owner can transmit
            // the packet formed by the odd AIVs.
            if (wave && router.worker / Stripes == (router.host() + Hosts - 1) % Hosts) {
                router.exchange<true>(pendingPackets, 0);
                if (router.worker % Stripes < Stripes / 2) trace.event(109);
            }
            const uint32_t packets = router.planWave(wave);
            if (!wave) pendingPackets = packets;
            if (wave == 1) {
                trace.event(39);
                router.foldPeers(0, 0, Hosts, Hosts);
                trace.event(40);
            }
#endif
            trace.mark(11);
            rendezvous();
            trace.mark(12);
#ifdef __DAV_C310_VEC__
            router.foldWave(wave, packets);
#endif
        }
#ifdef __DAV_C310_VEC__
        router.finishWaves(output, counts);
        trace.mark(21);
        router.retire();
#endif
        PipeBarrier<PIPE_ALL>();
        trace.mark(17);
        return;
    }
    trace.event(38);
    rendezvous();
    trace.mark(8);
#ifdef __DAV_C310_CUBE__
    constexpr auto scales = Replica ? Dispatch + CodeBytes : DispatchScale;
    groupedGemm<H, 2 * I>(base + Dispatch, base + scales, w1, meta1, nullptr, batch, counts, trace);
#elif defined(__DAV_C310_VEC__)
    router.activate(clamp, counts);
#endif
    trace.mark(9);
    rendezvous();
    trace.mark(10);
#ifdef __DAV_C310_CUBE__
    groupedGemm<I, H>(base + Hidden, base + HiddenScale, w2, meta2, base + Down, batch, counts, trace);
#elif defined(__DAV_C310_VEC__)
    const uint32_t packetCount = router.planReturns();
#endif
    trace.mark(11);
    rendezvous();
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
