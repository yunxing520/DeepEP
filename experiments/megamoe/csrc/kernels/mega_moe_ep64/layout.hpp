#pragma once

#include <cstdint>

namespace MegaMoeImpl::EP64 {
constexpr uint32_t Hosts = 4, Lanes = 16, World = Hosts * Lanes;
constexpr uint32_t Cubes = 28, Vectors = Cubes * 2, Stripes = 8;
constexpr uint32_t H = 4096, I = 1536, TopK = 8, Experts = 10;
constexpr uint32_t MaxBatch = 512, MaxSlots = MaxBatch * TopK;
constexpr uint32_t Pitch = 416, Rows = Experts * Pitch;
constexpr uint32_t Line = 512, StripeGroup = Stripes * Line;
constexpr uint32_t RouteBytes = sizeof(float) + TopK * sizeof(uint32_t);
constexpr uint32_t TokenBytes = H + RouteBytes + TopK * sizeof(float);
constexpr uint32_t InputBytes = (MaxBatch * TokenBytes + StripeGroup - 1) / StripeGroup * StripeGroup;
constexpr uint32_t PartialBytes = MaxBatch * H * sizeof(float);

// All addresses are relative to one zero-initialized, 512-byte aligned SHMEM allocation.
// Control lines are never reset. Dispatch and return each have their own generation.
constexpr uint32_t Sequence = 0;
constexpr uint32_t NetworkFlags = 512;
constexpr uint32_t LocalFlags = NetworkFlags + 2 * Hosts * Stripes * 512;
constexpr uint32_t ReturnFlags = LocalFlags + Lanes * Line;
constexpr uint32_t Histogram = ReturnFlags + World * Line;
constexpr uint32_t Inputs = Histogram + World * 64;
constexpr uint32_t Returned = Inputs + Hosts * InputBytes;
constexpr uint32_t Partials = Returned + Hosts * MaxSlots * H * 2;
constexpr uint32_t Inbox = Partials + Hosts * PartialBytes;
constexpr uint32_t Dispatch = Inbox + Hosts * PartialBytes;
constexpr uint32_t First = Dispatch + Rows * H;
constexpr uint32_t Hidden = First + Rows * (2 * I) * 2;
constexpr uint32_t Down = Hidden + Rows * I;
constexpr uint32_t Metadata = Down + Rows * H * 2;
constexpr uint32_t MetadataStride = MaxBatch * RouteBytes;
constexpr uint32_t WorkspaceBytes = 320U << 20;
static_assert(Metadata + World * MetadataStride <= WorkspaceBytes);
static_assert(Hosts * Stripes <= Vectors && Lanes <= Vectors);
static_assert(PartialBytes % StripeGroup == 0 && 448 * H * sizeof(float) % StripeGroup == 0);

// Source s is handled by worker s % Vectors. Its gateway is on this
// host at lane s % Lanes, and each source host has a dedicated UDMA QP.
struct LocalRoute {
    uint32_t peer, qp, input, metadata, commit, wait;
};

#ifdef __NPU_DEVICE__
__aicore__
#endif
constexpr LocalRoute localRoute(uint32_t rank, uint32_t source)
{
    const uint32_t qp = source / Lanes;
    return {rank / Lanes * Lanes + source % Lanes, qp,
            Inputs + qp * InputBytes, Metadata + source * MetadataStride,
            ReturnFlags + (qp * Lanes + rank % Lanes) * Line, ReturnFlags + source * Line};
}

struct Transfer {
    uint32_t src, dst, bytes, commit, wait;
};

// The remote flag on our stripe is indexed by our host. We wait on the
// reciprocal flag indexed by the peer host. QP0 belongs to SHMEM.
#ifdef __NPU_DEVICE__
__aicore__
#endif
constexpr Transfer transfer(bool returning, uint32_t host, uint32_t remote, uint32_t stripe, uint32_t batch)
{
    const uint32_t bytes = batch * (returning ? H * sizeof(float) : TokenBytes);
    const uint32_t chunk = (bytes + StripeGroup - 1) / StripeGroup * Line;
    const uint32_t src = returning ? Partials + remote * PartialBytes : Inputs + host * InputBytes;
    const uint32_t dst = returning ? Inbox + host * PartialBytes : src;
    const uint32_t flags = NetworkFlags + (returning * Hosts * Stripes + stripe) * Line;
    return {src + stripe * chunk, dst + stripe * chunk, chunk,
            flags + host * Stripes * Line, flags + remote * Stripes * Line};
}
}  // namespace MegaMoeImpl::EP64
