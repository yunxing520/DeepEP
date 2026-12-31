#pragma once

#include <cstdint>

namespace MegaMoeImpl::EP64 {
constexpr uint32_t Hosts = 4, Lanes = 16, World = Hosts * Lanes;
constexpr uint32_t Cubes = 28, Vectors = Cubes * 2, Stripes = 8;
constexpr uint32_t RemoteHosts = Hosts - 1;
// Each remote wave owns a consecutive subset of all eight input QPs.
// W1 can start FC1 on local rows before receiving any remote inputs.
#ifndef DEEPEP_EP64_WAVES
#define DEEPEP_EP64_WAVES 3
#endif
constexpr uint32_t DownPhases = DEEPEP_EP64_WAVES;
static_assert(3 <= DownPhases && DownPhases <= Stripes);
constexpr uint32_t GroupCount = DownPhases + 1;
#ifndef DEEPEP_EP64_FIRST_STRIPES
#define DEEPEP_EP64_FIRST_STRIPES (Stripes / DownPhases)
#endif
#ifndef DEEPEP_EP64_LAST_STRIPES
#define DEEPEP_EP64_LAST_STRIPES ((Stripes + DownPhases - 1) / DownPhases)
#endif
constexpr uint32_t FirstStripes = DEEPEP_EP64_FIRST_STRIPES, LastStripes = DEEPEP_EP64_LAST_STRIPES;
constexpr uint32_t LaunchStripes = 2, InputQueues = Stripes;
constexpr uint32_t FirstSubmit = 5;
constexpr uint32_t LocalFirst = 6;
constexpr uint32_t MaxGatherStripes = 14;
static_assert(LocalFirst + 2 == Stripes);
static_assert(FirstStripes > 0 && LastStripes > 0 && FirstStripes <= FirstSubmit);
static_assert(FirstStripes + LastStripes + DownPhases - 2 <= Stripes);
constexpr uint32_t InnerStripes = Stripes - FirstStripes - LastStripes;
static_assert(FirstStripes * RemoteHosts <= MaxGatherStripes);
static_assert(LastStripes * RemoteHosts + 1 <= MaxGatherStripes);
static_assert(((InnerStripes + DownPhases - 3) / (DownPhases - 2)) * RemoteHosts + 1 <= MaxGatherStripes);
// UDMA queues 0..2 serve gather workers. Queue 3 carries control traffic.
constexpr uint32_t DirectGroups = 0;
static_assert(Cubes <= 2 * Lanes && RemoteHosts * Stripes <= Cubes);
constexpr uint32_t MaxFoldParts = 2 * ((Cubes + RemoteHosts - 1) / RemoteHosts);
constexpr uint32_t H = 4096, I = 1536, TopK = 8;
#ifdef DEEPEP_EP64_REPLICA
constexpr bool Replica = true;
#else
constexpr bool Replica = false;
#endif
#ifdef DEEPEP_EP64_HOST_FOLD
constexpr bool HostFold = true;
static_assert(Replica);
#else
constexpr bool HostFold = false;
#endif
constexpr uint32_t Experts = Replica ? 11 : 10;
constexpr uint32_t MaxBatch = 512, MaxSlots = MaxBatch * TopK;
// Each final-fold reader needs at least one token. The same minimum
// also gives the six input packers per stripe nonempty work.
constexpr uint32_t MinFoldBatch = Vectors;
static_assert(Vectors % Stripes == 0);
constexpr uint32_t MaxStripeTokens = MaxBatch / Stripes;
#ifndef DEEPEP_EP64_RETURN_ROWS
#define DEEPEP_EP64_RETURN_ROWS 16
#endif
constexpr uint32_t ReturnRows = DEEPEP_EP64_RETURN_ROWS;
constexpr uint32_t ReturnWindows = MaxStripeTokens / ReturnRows;
constexpr uint32_t PacketOffset = 24;
constexpr uint32_t CutEntries = PacketOffset + 8;
static_assert(MaxFoldParts + 1 <= PacketOffset);
static_assert(ReturnRows == 8 || ReturnRows == 16 || ReturnRows == 32 || ReturnRows == MaxStripeTokens);
static_assert(ReturnWindows <= CutEntries - PacketOffset);
// Before compaction a slot can receive at most one hit per source token.
// After compaction allow up to twice the mean rank load, including M16 padding.
constexpr uint32_t Pitch = Replica ? MaxBatch : 416;
constexpr uint32_t Rows = Replica ? 2 * MaxSlots : Experts * Pitch;
constexpr uint32_t Line = 512, StripeGroup = Stripes * Line;
constexpr uint32_t RouteBytes = TopK * (sizeof(uint32_t) + sizeof(float));
constexpr uint32_t Rotation = 256, ScaleGroup = 32;
static_assert(H % Rotation == 0 && I % Rotation == 0);
constexpr uint32_t CodeBytes = H / 2, ScaleBytes = H / ScaleGroup;
constexpr uint32_t PayloadBytes = CodeBytes + ScaleBytes;
constexpr uint32_t TokenBytes = PayloadBytes + RouteBytes;
constexpr uint32_t InputBytes = (MaxBatch * TokenBytes + StripeGroup - 1) / StripeGroup * StripeGroup;
constexpr uint32_t PacketBytes = (H + sizeof(float) + 63) / 64 * 64;
constexpr uint32_t PartialBytes = MaxSlots * PacketBytes;
constexpr uint32_t InvalidSlot = ~0U;

#ifdef __NPU_DEVICE__
__aicore__
#endif
constexpr uint32_t rowsFor(uint32_t batch, uint32_t expert)
{
    return (batch * TopK + Experts - 1 - expert) / Experts;
}

#ifdef __NPU_DEVICE__
__aicore__
#endif
constexpr uint32_t activeStripes(uint32_t batch)
{
    if (!Replica || HostFold) return Stripes;
    constexpr uint32_t targetBytes = 16 * 1024;
    const uint32_t queues = (batch * TokenBytes + targetBytes - 1) / targetBytes;
    return queues < Stripes ? queues : Stripes;
}

#ifdef __NPU_DEVICE__
__aicore__
#endif
constexpr uint32_t stripeTokens(uint32_t batch)
{
    const auto stripes = activeStripes(batch);
    return (batch + stripes - 1) / stripes;
}

// With AIV1 busy on the other wave, place two Gate/Up slots on AIV0.
// Its low 24 KiB contain the activation and H256 scratch buffers.
constexpr uint32_t PairUB = (HostFold ? 24 : 64) * 1024;
constexpr uint32_t PairRows = HostFold ? 112 : 128, PairStride = 2 * Rotation;
constexpr uint32_t PairBytes = PairRows * PairStride * sizeof(uint16_t);
static_assert(PairUB + (HostFold ? 2 : 1) * PairBytes <= 248 * 1024);
constexpr uint32_t PairFull = 12, PairEmpty = 14, SecondAiv = 16;
constexpr uint32_t PairColumns = I / Rotation;
struct ProjectionJob {
    uint32_t expert, row, count, col;
};

#ifdef __NPU_DEVICE__
__aicore__
#endif
constexpr uint32_t projectionGroups(bool first, uint32_t batch)
{
    return batch <= 60 ? 1 : (first ? 4 : 2);
}

#ifdef __NPU_DEVICE__
__aicore__
#endif
constexpr uint32_t projectionJobs(bool first, uint32_t batch)
{
    return Experts * projectionGroups(first, batch) * (first ? PairColumns : H / Rotation);
}

// Share the schedule between the AIC producer and both AIV consumers.
// Align internal boundaries to M16 and preserve the exact last row.
#ifdef __NPU_DEVICE__
__aicore__
#endif
constexpr ProjectionJob projectionJob(bool first, uint32_t batch, uint32_t job)
{
    const uint32_t groups = projectionGroups(first, batch);
    const uint32_t columns = first ? PairColumns : H / Rotation;
    const uint32_t expert = job / columns / groups;
    const uint32_t part = job / columns % groups;
    const uint32_t rows = rowsFor(batch, expert);
    const uint32_t align = groups * 16;
    const uint32_t start = (rows * part + align - 1) / align * 16;
    const uint32_t end = part + 1 == groups ? rows : (rows * (part + 1) + align - 1) / align * 16;
    return {expert, expert * Pitch + start, end - start, job % columns * Rotation};
}

// Disjoint 32-byte slices let the AIVs publish prepacked inputs without
// requiring a padded row count or a per-token loop.
constexpr uint32_t CodeWorkers = 48, ScaleWorkers = 4;
static_assert(CodeWorkers + ScaleWorkers + 3 <= Vectors);
struct InputSlice {
    uint32_t offset, bytes;
};

#ifdef __NPU_DEVICE__
__aicore__
#endif
constexpr InputSlice inputSlice(uint32_t bytes, uint32_t worker, uint32_t workers)
{
    const uint32_t blocks = bytes / 32;
    const uint32_t first = blocks * worker / workers;
    const uint32_t end = blocks * (worker + 1) / workers;
    return {first * 32, (end - first) * 32};
}

// All addresses are relative to one zero-initialized, 512-byte aligned SHMEM allocation.
// Control lines are never reset. Dispatch and return each have their own generation.
constexpr uint32_t Sequence = 0;
constexpr uint32_t NetworkFlags = 512;
constexpr uint32_t LocalFlags = NetworkFlags + 2 * Hosts * Stripes * Line;
constexpr uint32_t ReturnFlags = LocalFlags + Lanes * Line;
constexpr uint32_t Histogram = ReturnFlags + World * Line;
constexpr uint32_t Inputs = Histogram + World * 64;
constexpr uint32_t Returned = Inputs + Hosts * InputBytes;
constexpr uint32_t Inbox = Returned + Hosts * PartialBytes;
constexpr uint32_t Send = Inbox + Hosts * PartialBytes;
constexpr uint32_t Dispatch = Send + Rows * PacketBytes;
constexpr uint32_t DispatchScale = Dispatch + Rows * H / 2;
constexpr uint32_t Hidden = DispatchScale + Rows * ScaleBytes;
constexpr uint32_t HiddenScale = Hidden + Rows * I / 2;
constexpr uint32_t Down = HiddenScale + Rows * I / 32;
constexpr uint32_t Metadata = Down + Rows * H * 2;
constexpr uint32_t MetadataStride = MaxBatch * RouteBytes;
constexpr uint32_t FoldPlan = Metadata + World * MetadataStride;
constexpr uint32_t ReceivePlan = FoldPlan + Hosts * MaxBatch * sizeof(uint32_t);
static_assert(2 * Hosts * MaxBatch <= MaxSlots);
constexpr uint32_t ReplicaWorkspaceBytes = 272U << 20;
constexpr uint32_t WorkspaceBytes = Replica ? ReplicaWorkspaceBytes : 208U << 20;
// Host folding uses a different layout after Inputs. A source host can
// start before its partner is available. The first group reserves room
// for appending expert rows from the second source.
constexpr uint32_t WaveRows = Rows + Experts * 256;
static_assert(!Replica || Rows + (DownPhases - 1) * Experts * 16 <= WaveRows);
constexpr uint32_t HostSend = Returned;
constexpr uint32_t HostInbox = HostSend + Hosts * MaxBatch * PacketBytes;
constexpr uint32_t WaveInput = HostInbox + Hosts * MaxBatch * PacketBytes;
constexpr uint32_t WaveHidden = WaveInput + 2 * WaveRows * PayloadBytes;
constexpr uint32_t WaveScale = WaveHidden + 2 * WaveRows * I / 2;
constexpr uint32_t WaveDown = WaveScale + 2 * WaveRows * I / ScaleGroup;
constexpr uint32_t WaveMap = WaveDown + 2 * WaveRows * H * 2;
constexpr uint32_t WaveSlots = WaveMap + World * MetadataStride;
constexpr uint32_t WaveReceive = WaveSlots + Hosts * MaxBatch * 4;
constexpr uint32_t WaveHist = WaveReceive + Hosts * MaxBatch * 4;
constexpr uint32_t WaveCounts = WaveHist + GroupCount * Cubes * 64;
constexpr uint32_t WavePlans = WaveCounts + GroupCount * 64;
constexpr uint32_t WaveCuts = WavePlans + GroupCount * 256;
constexpr uint32_t WaveFlags = (WaveCuts + Hosts * Stripes * CutEntries * 4 + Line - 1) / Line * Line;
constexpr uint32_t MaxGroupPairs = (Rows / PairRows + Experts) * PairColumns;
constexpr uint32_t HistogramReady = WaveFlags;
constexpr uint32_t GatherReady = HistogramReady + GroupCount * Cubes * Line;
// The direct path uses no wave histograms. A distinct generation on
// each launch makes these lines safe to share across batch transitions.
constexpr uint32_t SourceReady = HistogramReady;
static_assert(SourceReady + World * Line <= GatherReady);
constexpr uint32_t LayoutReady = GatherReady + GroupCount * Cubes * Line;
constexpr uint32_t GroupReady = LayoutReady + GroupCount * Line;
constexpr uint32_t PairReady = GroupReady + GroupCount * Line;
constexpr uint32_t MapReady = PairReady + GroupCount * MaxGroupPairs * Line;
constexpr uint32_t PlanReady = MapReady + DownPhases * Lanes * Line;
constexpr uint32_t FoldReady = PlanReady + Hosts * Stripes * Line;
constexpr uint32_t StripeReady = FoldReady + Hosts * Stripes * MaxFoldParts * Line;
// Keep the input and local control region at the same address across
// consecutive small/large launches on the shared replica workspace.
constexpr uint32_t WindowFlags = StripeReady + Hosts * Stripes * Line;
// The 16 column producers for an M tile own consecutive flags. The
// last column collects them and commits the M16 sectors to peer readers.
constexpr uint32_t DownColumns = H / Rotation;
constexpr uint32_t ColumnGroup = 4;
// For wave scheduling, a column producer need not wait for another
// column. Only the FC2 tile which consumes all six checks their credits.
constexpr uint32_t PairGroup = HostFold ? 1 : 6;
static_assert(DownColumns % ColumnGroup == 0 && PairColumns % PairGroup == 0);
constexpr uint32_t ColumnSlots = Cubes * 32;
constexpr uint32_t ColumnReady = WindowFlags + ReturnWindows * Hosts * Stripes * Line;
constexpr uint32_t RowReady = ColumnReady + DownPhases * ColumnSlots * Line;
constexpr uint32_t SectorRows = 16;
constexpr uint32_t WaveEnd = RowReady + 2 * (WaveRows / SectorRows) * Line;
static_assert(WaveRows % SectorRows == 0 && DownColumns == 16);
// The generation of each packer spans both small and large replays.
// Keep these lines at a fixed offset, below the calibration workspace.
constexpr uint32_t PackReady = ReplicaWorkspaceBytes - (2 * World + Vectors) * Line;
constexpr uint32_t MetadataPackers = Vectors - Stripes;
static_assert(Vectors % Stripes == 0);
static_assert(!Replica || WaveEnd <= PackReady);
static_assert(!Replica || FoldPlan + MaxSlots * sizeof(uint32_t) <= WaveFlags);
static_assert(Hosts * Stripes <= Vectors && Lanes <= Vectors);
static_assert(TokenBytes == 2240 && PacketBytes == 4160);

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

// Each QP owns a self-contained input slice with matching output slots.
#ifdef __NPU_DEVICE__
__aicore__
#endif
constexpr uint32_t stripeBegin(uint32_t batch, uint32_t stripe)
{
    return stripe * batch / Stripes;
}

#ifdef __NPU_DEVICE__
__aicore__
#endif
constexpr uint32_t stripeWidth(uint32_t batch, uint32_t stripe)
{
    return stripeBegin(batch, stripe + 1) - stripeBegin(batch, stripe);
}

static_assert((MaxStripeTokens * TokenBytes) % Line == 0);

// A stripe is a permutation of the 16 lanes on each host. Its inverse
// is the same XOR, so the return PUT reaches the original source lane.
static_assert(2 * Stripes == Lanes && (Lanes & (Lanes - 1)) == 0);
#ifdef __NPU_DEVICE__
__aicore__
#endif
constexpr uint32_t gatewayLane(uint32_t lane, uint32_t stripe)
{
    return HostFold ? lane ^ (stripe * 2) : lane;
}

struct Transfer {
    uint32_t src, dst, bytes, commit, wait;
};

// The remote flag on our stripe is indexed by our host. We wait on the
// reciprocal flag indexed by the peer host. QP0 belongs to SHMEM.
#ifdef __NPU_DEVICE__
__aicore__
#endif
constexpr Transfer transfer(bool returning, uint32_t host, uint32_t remote, uint32_t stripe, uint32_t batch,
                            uint32_t packets, uint32_t window = 0, uint32_t packetStart = 0)
{
    const uint32_t group = activeStripes(batch) * Line;
    // Host-fold commits refer to complete token stripes. Rounding each
    // transfer up to a line would skip the start of the next stripe.
    const uint32_t inputChunk = (batch * TokenBytes + group - 1) / group * Line;
    if (HostFold && returning) {
        const uint32_t first = stripeBegin(batch, stripe) + packetStart;
        const uint32_t flags = WindowFlags + (window * Hosts * Stripes + stripe) * Line;
        return {HostSend + (remote * MaxBatch + first) * PacketBytes,
                HostInbox + (host * MaxBatch + first) * PacketBytes, packets * PacketBytes,
                flags + host * Stripes * Line, flags + remote * Stripes * Line};
    }
    const uint32_t inputOffset = HostFold ? stripeBegin(batch, stripe) * TokenBytes : stripe * inputChunk;
    const uint32_t inputSize = HostFold ? stripeWidth(batch, stripe) * TokenBytes : inputChunk;
    const uint32_t offset = returning ? stripe * stripeTokens(batch) * TopK * PacketBytes : inputOffset;
    const uint32_t bytes = returning ? packets * PacketBytes : inputSize;
    const uint32_t src = returning ? Returned + remote * PartialBytes : Inputs + host * InputBytes;
    const uint32_t dst = returning ? Inbox + host * PartialBytes : src;
    const uint32_t flags = NetworkFlags + (returning * Hosts * Stripes + stripe) * Line;
    return {src + offset, dst + offset, bytes,
            flags + host * Stripes * Line, flags + remote * Stripes * Line};
}
}  // namespace MegaMoeImpl::EP64
