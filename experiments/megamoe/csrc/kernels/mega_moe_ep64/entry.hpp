#pragma once

#include "kernel_operator.h"
#include <c_api/asc_simd.h>
#include "transport.hpp"
#include "kernels/mega_moe/catlass_gmm/liquid_packtail.hpp"
#ifdef __DAV_C310_VEC__
#define DEEPEP_EP32_TOKEN_INT8 1
#include "kernels/mega_moe/epilogue/activation/swiglu_activation.hpp"
#include "kernels/mega_moe/catlass_gmm/liquid_gemm.hpp"
#endif

namespace MegaMoeImpl::EP64 {
using namespace AscendC;

// ref-balanced assigns consecutive occurrences to experts in round-robin
// order. A 358..410 row expert needs two issues of the existing M<=256 tile.
__aicore__ inline uint32_t rowsFor(uint32_t batch, uint32_t expert)
{
    return (batch * TopK + Experts - 1 - expert) / Experts;
}

template<uint32_t N, uint32_t K>
__aicore__ inline void project(GM_ADDR x, GM_ADDR w, GM_ADDR meta, GM_ADDR y, uint32_t batch)
{
#ifdef __DAV_C310_VEC__
    if (GetSubBlockIdx() != 0) return;
#endif
    Liquid::Packed::Pipeline pipeline;
    pipeline.Begin();
    const uint32_t core = GetBlockIdx() / GetTaskRation();
    for (uint32_t tile = core; tile < Experts * 2 * (N / 256); tile += Cubes) {
        const uint32_t group = tile / (N / 256), expert = group / 2;
        const uint32_t col = tile % (N / 256) * 256, start = (group % 2) * (Pitch / 2);
        const uint32_t count = start ? rowsFor(batch, expert) - start : Pitch / 2;
        auto* params = meta + expert * N * (K / 32);
        pipeline.Produce(w + expert * N * (K / 128 * 68), params, N, K, col, 256);
        pipeline.Compute(x, params, y, N, K, expert * Pitch + start, col, col, count, 256);
    }
    pipeline.End();
}

#ifdef __DAV_C310_VEC__
// PackTail's four decoder banks end at byte 200704. Preserve each worker's
// inverse route and token scale in the upper UB across both projections.
constexpr uint32_t RoutesUB = 200 * 1024, ScalesUB = RoutesUB + MaxSlots * 4;
static_assert(ScalesUB + MaxSlots * 4 <= 248 * 1024);
constexpr uint32_t SlotBits = 12, SourceBits = 6, RowShift = SlotBits + SourceBits;
static_assert(MaxSlots == 1U << SlotBits && World == 1U << SourceBits && Rows < 1U << (32 - RowShift));

struct Router : Gateway {
    uint32_t used = 0;

    // Each source has exactly one worker on this expert rank. Its histogram
    // supplies the exclusive per-expert prefix for the second pass.
    __aicore__ inline void dispatch(GM_ADDR counts)
    {
        auto ids = ub<uint32_t>(8192, MaxSlots);
        auto scale = ub<float>(24576, MaxBatch);
        auto hist = ub<uint32_t>(28672, World * 16);
        auto routes = ub<uint32_t>(RoutesUB, MaxSlots);
        auto scales = ub<float>(ScalesUB, MaxSlots);
        // Stage only scales and IDs once per source. TopK weights are consumed
        // by the gateway from its own input packet during reduction.
        for (uint32_t source = worker; source < World; source += Vectors) {
            const auto route = localRoute(rank, source);
            fetch(route, route.metadata, route.input + batch * H, batch * RouteBytes);
        }
        for (uint32_t source = worker; source < World; source += Vectors) {
            const auto route = localRoute(rank, source);
            drain(route);
            fence<HardEvent::S_MTE2>();
            DataCopy(ids, gm<uint32_t>(base + route.metadata + batch * 4), batch * TopK);
            fence<HardEvent::MTE2_S>();
            for (uint32_t i = 0; i < 16; ++i) hist.SetValue(i, 0);
            for (uint32_t j = 0; j < batch * TopK; ++j) {
                const uint32_t id = ids.GetValue(j);
                if (id >= World * Experts) trap();
                const uint32_t e = id - rank * Experts;
                if (e < Experts) hist.SetValue(e, hist.GetValue(e) + 1);
            }
            fence<HardEvent::S_MTE3>();
            DataCopy(gm<uint32_t>(base + Histogram + source * 64), hist, 16);
            fence<HardEvent::MTE3_S>();
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        DataCopy(hist, gm<uint32_t>(base + Histogram), World * 16);
        fence<HardEvent::MTE2_S>();
        auto offsets = ub<uint32_t>(32768, 16);
        if (worker == 0) {
            for (uint32_t e = 0; e < Experts; ++e) {
                uint32_t total = 0;
                for (uint32_t s = 0; s < World; ++s) total += hist.GetValue(s * 16 + e);
                if (total != rowsFor(batch, e)) trap();
                offsets.SetValue(e, total);
            }
            fence<HardEvent::S_MTE3>();
            DataCopy(gm<uint32_t>(counts), offsets, 16);
            fence<HardEvent::MTE3_S>();
        }
        for (uint32_t source = worker; source < World; source += Vectors) {
            const auto route = localRoute(rank, source);
            fence<HardEvent::S_MTE2>();
            DataCopy(ids, gm<uint32_t>(base + route.metadata + batch * 4), batch * TopK);
            DataCopy(scale, gm<float>(base + route.metadata), batch);
            fence<HardEvent::MTE2_S>();
            for (uint32_t e = 0; e < Experts; ++e) {
                uint32_t prefix = e * Pitch;
                for (uint32_t s = 0; s < source; ++s) prefix += hist.GetValue(s * 16 + e);
                offsets.SetValue(e, prefix);
            }
            for (uint32_t j = 0; j < batch * TopK; ++j) {
                const uint32_t e = ids.GetValue(j) - rank * Experts;
                if (e >= Experts) continue;
                const uint32_t row = offsets.GetValue(e);
                if (row >= (e + 1) * Pitch || used >= MaxSlots) trap();
                offsets.SetValue(e, row + 1);
                routes.SetValue(used, (row << RowShift) | (source << SlotBits) | j);
                scales.SetValue(used++, scale.GetValue(j / TopK));
                fetch(route, Dispatch + row * H, route.input + j / TopK * H, H);
            }
        }
        // All remote GETs must complete before the mixed-core GMM1 barrier.
        for (uint32_t source = worker; source < World; source += Vectors)
            drain(localRoute(rank, source));
    }

    __aicore__ inline void activate(float clamp) const
    {
        auto routes = ub<uint32_t>(RoutesUB, MaxSlots);
        auto scales = ub<float>(ScalesUB, MaxSlots);
        auto src = ub<bfloat16_t>(0, 2 * I);
        auto sf = ub<float>(128 * 1024, 12 * 8);
        auto quant = ub<int8_t>(16384, I);
        Activation::GatedActivationTileContext<bfloat16_t> tile{};
        tile.gate = reinterpret_cast<__ubuf__ bfloat16_t*>(src.GetPhyAddr());
        tile.up = tile.gate + 128;
        tile.output = reinterpret_cast<__ubuf__ bfloat16_t*>(8192);
        tile.inputRowStrideElements = 256;
        tile.outputRowStrideElements = 128;
        tile.rowLoopCount = I / 128;
        tile.fullVectorLoopCount = 2;
        for (uint32_t i = 0; i < used; ++i) {
            const uint32_t row = routes.GetValue(i) >> RowShift;
            DataCopy(src, gm<bfloat16_t>(base + First + row * 4 * I), 2 * I);
            for (uint32_t t = 0; t < I / 128; ++t) sf.SetValue(t * 8, scales.GetValue(i));
            fence<HardEvent::S_V>();
            fence<HardEvent::MTE2_V>();
            Activation::RunSwiGLU<bfloat16_t, false, false>(tile, {clamp});
            PipeBarrier<PIPE_V>();
            Liquid::Quant<0x4380>(tile.output, reinterpret_cast<__ubuf__ uint16_t*>(12288), nullptr,
                                  reinterpret_cast<__ubuf__ int8_t*>(quant.GetPhyAddr()), I);
            fence<HardEvent::V_MTE3>();
            DataCopy(gm<int8_t>(base + Hidden + row * I), quant, I);
            fence<HardEvent::MTE3_S>();
            fence<HardEvent::MTE3_MTE2>();
        }
    }

    __aicore__ inline void combine(GM_ADDR output) const
    {
        auto routes = ub<uint32_t>(RoutesUB, MaxSlots);
        for (uint32_t i = 0; i < used; ++i) {
            const uint32_t item = routes.GetValue(i), source = (item >> SlotBits) % World;
            const uint32_t slot = source / Lanes * MaxSlots + item % MaxSlots;
            returnRow(localRoute(rank, source), Returned + slot * H * 2, Down + (item >> RowShift) * H * 2);
        }
        finishReturns();
        auto sum = ub<float>(0, H);
        auto tmp = ub<float>(16384, H);
        auto value = ub<bfloat16_t>(32768, H);
        auto ids = ub<uint32_t>(40960, TopK);
        auto weights = ub<float>(41024, TopK);
        for (uint32_t t = worker; t < Hosts * batch; t += Vectors) {
            const uint32_t src = t / batch, token = t % batch;
            auto* id = base + Inputs + src * InputBytes + batch * (H + 4) + token * TopK * 4;
            fence<HardEvent::S_MTE2>();
            DataCopy(ids, gm<uint32_t>(id), TopK);
            DataCopy(weights, gm<float>(id + batch * TopK * 4), TopK);
            Duplicate(sum, 0.0f, H);
            fence<HardEvent::MTE2_S>();
            PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < TopK; ++j) {
                if (ids.GetValue(j) / (Lanes * Experts) != host()) continue;
                const uint32_t slot = src * MaxSlots + token * TopK + j;
                DataCopy(value, gm<bfloat16_t>(base + Returned + slot * H * 2), H);
                fence<HardEvent::MTE2_V>();
                Cast(tmp, value, RoundMode::CAST_NONE, H);
                PipeBarrier<PIPE_V>();
                Muls(tmp, tmp, weights.GetValue(j), H);
                PipeBarrier<PIPE_V>();
                Add(sum, sum, tmp, H);
                fence<HardEvent::V_MTE2>();
                PipeBarrier<PIPE_V>();
            }
            fence<HardEvent::V_MTE3>();
            DataCopy(gm<float>(base + Partials + src * PartialBytes + token * H * 4), sum, H);
            fence<HardEvent::MTE3_V>();
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        exchange<true>();
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        for (uint32_t t = worker; t < batch; t += Vectors) {
            Duplicate(sum, 0.0f, H);
            PipeBarrier<PIPE_V>();
            for (uint32_t src = 0; src < Hosts; ++src) {
                const uint32_t offset = (src == host() ? Partials : Inbox) + src * PartialBytes;
                DataCopy(tmp, gm<float>(base + offset + t * H * 4), H);
                fence<HardEvent::MTE2_V>();
                Add(sum, sum, tmp, H);
                fence<HardEvent::V_MTE2>();
                PipeBarrier<PIPE_V>();
            }
            Cast(value, sum, RoundMode::CAST_RINT, H);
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

__aicore__ inline void run(GM_ADDR base, GM_ADDR x, GM_ADDR scales, GM_ADDR ids, GM_ADDR weights,
                           GM_ADDR w1, GM_ADDR meta1, GM_ADDR w2, GM_ADDR meta2, GM_ADDR output,
                           GM_ADDR counts, uint32_t rank, uint32_t batch, uint32_t epoch, float clamp, uint64_t ffts)
{
    InitSocState();
    util_set_ffts_config(ffts);
#ifdef __DAV_C310_VEC__
    Router router{{base, rank, batch, epoch, static_cast<uint32_t>(GetBlockIdx())}};
    router.publish(x, scales, ids, weights);
    router.dispatch(counts);
#endif
    rendezvous();
    project<2 * I, H>(base + Dispatch, w1, meta1, base + First, batch);
    rendezvous();
#ifdef __DAV_C310_VEC__
    router.activate(clamp);
#endif
    rendezvous();
    project<H, I>(base + Hidden, w2, meta2, base + Down, batch);
    rendezvous();
#ifdef __DAV_C310_VEC__
    router.combine(output);
#endif
    PipeBarrier<PIPE_ALL>();
}
}  // namespace MegaMoeImpl::EP64
