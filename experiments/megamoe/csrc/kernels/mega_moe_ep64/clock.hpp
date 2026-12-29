#pragma once

#include "kernel_operator.h"
#include <c_api/asc_simd.h>
#include "transport.hpp"

namespace MegaMoeImpl::EP64 {
// Calibration runs between forwards. Use two separate cache lines per link,
// beyond the data workspace, so no forward or replay generation is consumed.
constexpr uint32_t ClockBase = ReplicaWorkspaceBytes - 2 * World * Line;
static_assert(ClockBase >= FoldPlan + MaxSlots * sizeof(uint32_t));
constexpr uint32_t ClockSamples = 64;

#ifdef __DAV_C310_VEC__
__aicore__ inline void clockSend(GM_ADDR link, uint32_t peer, uint32_t generation, bool local)
{
    auto seq = ub<uint32_t>(8192, 8);
    seq.SetValue(0, generation);
    fence<HardEvent::S_MTE3>();
    DataCopy(gm<uint32_t>(link), seq, 8);
    fence<HardEvent::MTE3_S>();
    if (local) {
        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
            link + Line, link, nullptr, 32, peer, 0);
        aclshmemx_udma_qp_quiet(peer, 0);
    } else {
        auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(1024);
        RocePublishCommit(link + Line, link, peer, scratch, 1);
        RoceFinishOutstanding(peer, scratch, 1);
    }
}

__aicore__ inline void clockSamples(GM_ADDR base, GM_ADDR samples, uint32_t rank, uint32_t pass)
{
    const uint32_t worker = GetBlockIdx();
    if (rank && worker != 0) return;
    const uint64_t start = GetSystemCycle();
    for (uint32_t client = rank ? rank : worker + 1; client < World; client += Vectors) {
        auto* link = base + ClockBase + 2 * client * Line;
        auto* result = reinterpret_cast<__gm__ uint64_t*>(samples) + client * ClockSamples * 2;
        for (uint32_t i = 0; i < ClockSamples; ++i) {
            const uint32_t generation = pass * ClockSamples + i + 1;
            const uint64_t sent = GetSystemCycle();
            if (rank) clockSend(link, 0, generation, client < Lanes);
            while (ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(link + Line)) != generation) {
                if (GetSystemCycle() - start > 500000000ULL) return;
            }
            const uint64_t received = GetSystemCycle();
            const uint64_t reply = GetSystemCycle();
            if (!rank) clockSend(link, client, generation, client < Lanes);
            WriteGmBypassDCache(result + 2 * i, rank ? sent : received);
            WriteGmBypassDCache(result + 2 * i + 1, rank ? received : reply);
        }
        if (rank) break;
    }
}
#endif
}  // namespace MegaMoeImpl::EP64
