#pragma once

#include "layout.hpp"
#include <type_traits>
#include <catlass/gemm/block/block_mmad.hpp>
#include <catlass/gemm/dispatch_policy.hpp>
#include <catlass/gemm/gemm_type.hpp>
#include <catlass/layout/layout.hpp>
#include <tla/layout.hpp>

namespace MegaMoeImpl::EP64 {
template<class T, class Layout>
__aicore__ inline auto tensor(GM_ADDR ptr, Layout layout)
{
    AscendC::GlobalTensor<T> data;
    data.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr));
    return tla::MakeTensor(data, layout, Catlass::Arch::PositionGM{});
}

// FIX writes two N256 results to adjacent columns of the same AIV's
// mailbox. Wait once per pair and publish only after the up store.
struct PairDestination {
    uint32_t rows, slot, offset;
#ifdef DEEPEP_EP64_CORE_TRACE
    StageTrace trace;
    uint32_t tile;
#endif
};

constexpr AscendC::FixpipeConfig PairConfig{AscendC::CO2Layout::ROW_MAJOR, true};
struct PairStore {
    template<class TensorL0C>
    __aicore__ inline void operator()(const PairDestination& out, const TensorL0C& src, uint8_t unitFlag = 0) const
    {
        // The normal path alternates AIVs. With host folding, the low
        // flag bit and the UB address alternate together on AIV0.
        const uint32_t target = HostFold ? out.slot : out.slot * SecondAiv;
        const uint32_t buffer = PairUB + (HostFold ? out.slot * PairBytes : 0);
        if (out.offset == 0) {
#ifdef DEEPEP_EP64_CORE_TRACE
            out.trace.tileEvent(pairTraceSlot(out.tile));
#endif
            asc_sync_intra_wait(PIPE_FIX, target | PairEmpty);
#ifdef DEEPEP_EP64_CORE_TRACE
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
            out.trace.tileEvent(pairTraceSlot(out.tile) + 1);
#endif
        }
        AscendC::LocalTensor<bfloat16_t> dst(AscendC::TPosition::VECCALC,
            buffer + out.offset * sizeof(bfloat16_t), PairRows * PairStride - out.offset);
        AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> params{};
        params.mSize = out.rows;
        params.nSize = Rotation;
        params.srcStride = tla::get<1, 1>(src.stride()) / tla::get<0, 0>(src.stride());
        params.dstStride = PairStride;
        params.quantPre = ::QuantMode_t::F322BF16;
        params.unitFlag = unitFlag;
        params.dualDstCtl = 0;
        params.subBlockId = HostFold ? 0 : out.slot;
        AscendC::Fixpipe<bfloat16_t, float, PairConfig>(dst, src.data()[src.layout()(src.coord())], params);
        if (out.offset != 0) asc_sync_intra_arrive(PIPE_FIX, target | PairFull);
    }
};

template<class Base>
struct PairedCopy : Base {
    template<class> using CopyL0CToDst = PairStore;
};

// Both operands are K-contiguous E2M1, with one E8M0 byte per 32 K values.
// Each tile spans all of K so the accumulator is rounded only once by FIX.
template<uint32_t K, uint32_t N, uint32_t M>
__aicore__ inline void project(GM_ADDR x, GM_ADDR sx, GM_ADDR w, GM_ADDR sw, GM_ADDR y, uint32_t batch,
                                GM_ADDR counts, StageTrace trace, Wave wave = {})
{
    using Arch = Catlass::Arch::Ascend950;
    using Row = Catlass::layout::RowMajor;
    using Col = Catlass::layout::ColumnMajor;
    using F4 = float4_e2m1x2_t;
    using Scale = float8_e8m0_t;
    constexpr bool first = N == 2 * I;
    // Gate and Up consume the same A tile in immediate succession. Four
    // 1024-wide strips retain all of K; B continues to alternate buffers.
    constexpr bool retainGateInput = HostFold && first;
    constexpr uint32_t transferK = retainGateInput ? 1024 : 512;
    constexpr uint32_t scaleTiles = retainGateInput ? 1 : (HostFold ? K / transferK : 8);
    constexpr uint32_t inputStages = retainGateInput ? K / transferK : 2;
    static_assert(!HostFold || K % transferK == 0);
    using Policy = Catlass::Gemm::MmadMx<Arch, true, scaleTiles, 1, retainGateInput, inputStages>;
    using L1 = tla::Shape<tla::Int<M>, tla::Int<256>, tla::Int<transferK>>;
    using L0 = tla::Shape<tla::Int<M>, tla::Int<256>, tla::Int<256>>;
    constexpr uint32_t rowStride = Replica && first ? PayloadBytes * 2 : K;
    constexpr uint32_t scaleStride = Replica && first ? PayloadBytes : K / 32;
    auto layoutA = tla::MakeLayout<F4, Row>(HostFold ? WaveRows : Rows, rowStride);
    auto layoutB = tla::MakeLayout<F4, Col>(K, N);
    auto scaleA = tla::MakeMxScaleLayout<Scale, Row, false>(HostFold ? WaveRows : Rows, scaleStride);
    auto scaleB = tla::MakeMxScaleLayout<Scale, Col, true>(K / 32, N);
    static_assert(!first || M <= PairRows);
    using BaseCopy = Catlass::Gemm::Tile::PackedMxTileCopyTla<
        Arch, F4, Row, F4, Col, Scale, decltype(scaleA), Scale, decltype(scaleB), bfloat16_t, Row, void>;
    using Copy = std::conditional_t<first, PairedCopy<BaseCopy>, BaseCopy>;
    using Block = Catlass::Gemm::Block::BlockMmadTla<Policy, L1, L0, F4, F4, bfloat16_t, void, Copy>;
    Catlass::Arch::Resource<Arch> resource;
    Block mm(resource);
    auto a = tensor<F4>(x, layoutA);
    auto sa = tensor<Scale>(sx, scaleA);
    ProjectionCursor<first, M> cursor{reinterpret_cast<__gm__ uint32_t*>(counts), batch, {wave}};
    ProjectionJob block, previous{};
    uint32_t pending = InvalidSlot;
    for (uint32_t job = AscendC::GetBlockIdx(); cursor.next(job, block); job += Cubes) {
        if (job < Cubes) trace.waveEvent(wave.index, first ? 1 : 4);
        auto b = tensor<F4>(w + block.expert * N * K / 2, layoutB);
        auto sb = tensor<Scale>(sw + block.expert * N * K / 32, scaleB);
        auto ta = GetTile(a, tla::MakeCoord(block.row, 0), tla::MakeShape(block.count, K));
        auto tsa = GetTile(sa, tla::MakeCoord(block.row, 0), tla::MakeShape(block.count, K / 32));
        const Catlass::GemmCoord shape(block.count, Rotation, K);
        for (uint32_t half = 0; half < (first ? 2U : 1U); ++half) {
            const uint32_t col = block.col + half * I;
            auto tb = GetTile(b, tla::MakeCoord(0, col), tla::MakeShape(K, Rotation));
            auto tsb = GetTile(sb, tla::MakeCoord(0, col), tla::MakeShape(K / 32, Rotation));
            if constexpr (first) {
                PairDestination dst{block.count, (job / Cubes) % 2, half * Rotation};
#ifdef DEEPEP_EP64_CORE_TRACE
                dst.trace = trace;
                dst.tile = job / Cubes;
#endif
                mm(ta, tb, dst, shape, tsa, tsb);
            } else {
                auto c = tensor<bfloat16_t>(y, tla::MakeLayout<bfloat16_t, Row>(HostFold ? WaveRows : Rows, N));
                auto tc = GetTile(c, tla::MakeCoord(block.row, col), tla::MakeShape(block.count, Rotation));
                mm(ta, tb, tc, shape, tsa, tsb);
                if constexpr (Replica) {
                    // Enqueue the next MMAD and store before collecting
                    // the previous tile. FIX_S is private to this queue.
                    if (pending != InvalidSlot) {
                        wave.publishTile(pending, previous);
                        if constexpr (HostFold) {
                            if (pending / Cubes < 24) trace.waveEvent(wave.index, 6 + pending / Cubes);
                        } else trace.tileEvent(100 + pending / Cubes);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
                    previous = block;
                    pending = job;
                }
            }
        }
        if constexpr (first) trace.tileEvent(pairTraceSlot(job / Cubes) + 2);
        else if constexpr (!Replica) trace.tileEvent(100 + job / Cubes);
    }
    if constexpr (!first && Replica) {
        if (pending != InvalidSlot) {
            wave.publishTile(pending, previous);
            if constexpr (HostFold) {
                if (pending / Cubes < 24) trace.waveEvent(wave.index, 6 + pending / Cubes);
            } else trace.tileEvent(100 + pending / Cubes);
        }
    }
    if constexpr (first) {
        if constexpr (HostFold) trace.waveEvent(wave.index, 2);
        else trace.event(35);
        asc_sync_intra_wait(PIPE_FIX, PairEmpty);
        asc_sync_intra_wait(PIPE_FIX, (HostFold ? 1 : SecondAiv) | PairEmpty);
        if constexpr (HostFold) asc_sync_intra_arrive(PIPE_FIX, DrainedCredit);
    }
}

template<uint32_t K, uint32_t N>
__aicore__ inline void groupedGemm(GM_ADDR x, GM_ADDR sx, GM_ADDR w, GM_ADDR sw, GM_ADDR y, uint32_t batch,
                                GM_ADDR counts, StageTrace trace, Wave wave = {})
{
    if (!Replica && batch <= 10) project<K, N, 16>(x, sx, w, sw, y, batch, counts, trace, wave);
    else if (!Replica && batch == 60) project<K, N, 64>(x, sx, w, sw, y, batch, counts, trace, wave);
    else if constexpr (N == 2 * I) project<K, N, PairRows>(x, sx, w, sw, y, batch, counts, trace, wave);
    else project<K, N, 256>(x, sx, w, sw, y, batch, counts, trace, wave);
}
}  // namespace MegaMoeImpl::EP64
