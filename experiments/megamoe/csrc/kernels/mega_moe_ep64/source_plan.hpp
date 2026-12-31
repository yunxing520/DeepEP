#pragma once

#include "layout.hpp"

namespace MegaMoeImpl::EP64 {
#ifdef __NPU_DEVICE__
#define EP64_INLINE __aicore__ inline
#else
#define EP64_INLINE inline
#endif

// Local source first. Group IDs are relative to the expert host, while
// packet addresses and final reduction order always use absolute hosts.
EP64_INLINE constexpr uint32_t sourceHost(uint32_t host, uint32_t group)
{
    return (host + group) % Hosts;
}

EP64_INLINE constexpr uint32_t alignRows(uint32_t count, uint32_t unit)
{
    return (count + unit - 1) / unit * unit;
}

constexpr uint32_t ShortRows = 48;

constexpr uint32_t FuseTailRows = 32;
static_assert((DownPhases - 1) * SectorRows + PairRows <= 256);
// Each nibble in the order word identifies a physical expert slot.
// Visit multi-tile experts before short ones to release the rows with
// the most dependent return windows earlier.
static_assert(Experts <= 11);
struct ExpertOrder {
    uint64_t hot = 0, ready = 0, deferred = 0;
    uint32_t hotBits = 0, readyBits = 0, deferredBits = 0;

    EP64_INLINE void add(uint32_t expert, uint32_t rows)
    {
        if (rows > PairRows) {
            hot |= uint64_t(expert) << hotBits;
            hotBits += 4;
        } else if (rows > FuseTailRows) {
            ready |= uint64_t(expert) << readyBits;
            readyBits += 4;
        } else {
            deferred |= uint64_t(expert) << deferredBits;
            deferredBits += 4;
        }
    }

    EP64_INLINE uint64_t packed() const
    {
        return hot | (ready << hotBits) | (deferred << (hotBits + readyBits));
    }
};

struct SourceSpan {
    uint32_t row, count, firstPair, capacity;

    EP64_INLINE uint32_t end() const { return row + capacity; }

    EP64_INLINE uint64_t packed() const
    {
        return uint64_t(row) | (uint64_t(count) << 16) | (uint64_t(firstPair) << 32) | (uint64_t(capacity) << 48);
    }

    EP64_INLINE static SourceSpan unpack(uint64_t word)
    {
        return {uint32_t(word & 65535), uint32_t((word >> 16) & 65535),
                uint32_t((word >> 32) & 65535), uint32_t(word >> 48)};
    }
};

static_assert(WaveRows < 65536 && MaxGroupPairs < 65536);
// Reserve room for a second hot span without requiring its histogram.
// Splitting an expert at an M16 boundary costs at most one extra block.
// A mismatched second group always fits in the remaining compact tail.
constexpr uint32_t SpareRows = WaveRows - Rows - 16 * Experts;
EP64_INLINE SourceSpan placeSpan(uint32_t& cursor, uint32_t& pair, uint32_t& spare, uint32_t count,
                                 uint32_t group, SourceSpan previous)
{
    uint32_t row = cursor;
    uint32_t capacity = alignRows(count, 16);
    if (group > 1) {
        // Only reserve rows for spans which can be served by one Gate/Up
        // tile. The final two waves share a sector only if they share its FC2.
        if (group + 1 == DownPhases && count && count <= FuseTailRows) capacity = PairRows;
        if (group == DownPhases && previous.count && previous.count <= FuseTailRows &&
            previous.count + count <= PairRows) {
            row = previous.row + previous.count;
        } else {
            cursor += capacity;
        }
    } else if (group == 0) {
        uint32_t extra = 0;
        if (count && count <= ShortRows) extra = PairRows - capacity;
        else if (count && count <= PairRows) extra = 256 - capacity;
        else if (count) {
            // Reserve at most one host's share of the supported row budget.
            constexpr uint32_t margin = 5 * 16;
            constexpr uint32_t limit = MaxSlots / Hosts;
            extra = capacity + margin < limit ? capacity + margin : limit;
        }
        if (extra > spare) extra = spare;
        spare -= extra;
        capacity += extra;
        cursor += capacity;
    } else {
        // Two short spans can share one FC1 invocation, including an
        // unaligned internal boundary. Every independent tile starts at M16.
        const bool compact = previous.count <= ShortRows && previous.count + count <= PairRows;
        const uint32_t append = previous.row + (compact ? previous.count : alignRows(previous.count, 16));
        if (append + count <= previous.end()) row = append;
        else cursor += alignRows(count, 16);
    }
    const SourceSpan span{row, count, pair, capacity};
    pair += (count + PairRows - 1) / PairRows * PairColumns;
    return span;
}

EP64_INLINE bool contiguous(SourceSpan a, SourceSpan b)
{
    return a.count && b.count && (b.row == a.row + a.count ||
                                   b.row == a.row + alignRows(a.count, 16));
}

// Keep every internal M boundary aligned. Spread the short tail across
// the tiles of a hot expert, retaining the original number of jobs.
EP64_INLINE constexpr uint32_t tileStart(uint32_t rows, uint32_t parts, uint32_t index)
{
    return index == parts ? rows : ((rows + 15) / 16 * index / parts) * 16;
}

EP64_INLINE constexpr uint32_t tileContaining(uint32_t rows, uint32_t parts, uint32_t offset)
{
    return ((offset / 16 + 1) * parts - 1) / ((rows + 15) / 16);
}

EP64_INLINE constexpr uint32_t phaseFor(uint32_t group)
{
    return group ? group - 1 : 0;
}

EP64_INLINE constexpr bool oddFoldOnly(uint32_t group)
{
    return group && group + 1 < DownPhases;
}

// Segment 0 covers local input. The remote segments cover the same
// token range on all three peers, ordered by stripe, then by peer.
struct Segment {
    uint32_t first, count;
};

EP64_INLINE constexpr uint32_t stripeCut(uint32_t group)
{
    if (!group) return 0;
    if (group == DownPhases) return Stripes;
    return FirstStripes + (group - 1) * InnerStripes / (DownPhases - 2);
}

EP64_INLINE constexpr Segment segmentFor(uint32_t group)
{
    if (group == 0) return {0, Stripes};
    const uint32_t first = stripeCut(group - 1);
    const uint32_t end = stripeCut(group);
    return {first * RemoteHosts, (end - first) * RemoteHosts};
}

struct Slice {
    uint32_t peer, stripe;

    EP64_INLINE constexpr uint32_t slot() const { return peer * Stripes + stripe; }
    EP64_INLINE constexpr uint32_t owner() const { return stripe * RemoteHosts + peer - 1; }
};

EP64_INLINE constexpr Slice remoteSlice(uint32_t owner)
{
    return {1 + owner % RemoteHosts, owner / RemoteHosts};
}

// The local stripes have their own cut points. Keep their packet
// ownership fixed, but append their input rows to the corresponding
// remote compute wave. No extra network traffic is generated.
EP64_INLINE constexpr uint32_t localGroup(uint32_t stripe)
{
    if (stripe < LocalFirst) return 0;
    return stripe == LocalFirst ? 1 + DownPhases / 2 : DownPhases;
}

EP64_INLINE constexpr uint32_t gatherStripes(uint32_t group)
{
    if (!group) return LocalFirst;
    return segmentFor(group).count + (group == localGroup(LocalFirst) || group == DownPhases);
}

// Leave the first return queues free while the other odd AIVs read G3.
// The input and output QPs for a stripe stay on their original owner.
constexpr uint32_t ThirdEntries = gatherStripes(3) * Lanes * MaxStripeTokens * TopK;
constexpr uint32_t ReaderBudget = Cubes - (ThirdEntries + MaxSlots - 1) / MaxSlots;
constexpr uint32_t FirstOwners = FirstStripes * RemoteHosts < ReaderBudget ? FirstStripes * RemoteHosts : ReaderBudget;
constexpr uint32_t ThirdReaders = Cubes - FirstOwners;
static_assert(ThirdReaders >= Lanes && segmentFor(3).first >= FirstOwners);
static_assert(gatherStripes(3) * Lanes * MaxStripeTokens * TopK <= ThirdReaders * MaxSlots);

EP64_INLINE constexpr Slice gatherSlice(uint32_t group, uint32_t position)
{
    if (!group) return {0, position};
    const auto segment = segmentFor(group);
    if (position < segment.count) return remoteSlice(segment.first + position);
    return {0, group == DownPhases ? Stripes - 1 : LocalFirst};
}

struct FoldTask {
    Slice slice;
    uint32_t part, workers;
};

// Rotate pair assignments so the first producer is also the input QP
// owner. While AIV0 runs the next gather and activation, AIV1 folds D0.
EP64_INLINE constexpr FoldTask foldTask(uint32_t worker, uint32_t group)
{
    const auto segment = segmentFor(group);
    const auto relative = (worker / 2 + Cubes - segment.first) % Cubes;
    const auto pos = relative % segment.count;
    const auto pairs = (Cubes - 1 - pos) / segment.count + 1;
    const auto part = relative / segment.count;
    const auto slice = group ? remoteSlice(segment.first + pos) : Slice{0, pos};
    if (oddFoldOnly(group)) return {slice, part, pairs};
    // The odd AIVs can post the prefix while the even AIVs run SwiGLU.
    // Give each set contiguous parts so the QP owner can submit in order.
    if (group + 1 == DownPhases)
        return {slice, part + (worker & 1 ? 0 : pairs), 2 * pairs};
    return {slice, part * 2 + ((worker & 1) ^ (group != 0)), pairs * 2};
}

// A token is indivisible. Include the INT8 encode cost as well as the
// number of BF16 reads so clustered P99 hits do not all land on one AIV.
EP64_INLINE constexpr uint32_t foldCost(uint32_t hits)
{
    return hits ? hits + 2 : 0;
}

template<class Costs>
EP64_INLINE uint32_t splitStripe(const Costs& cumulative, uint32_t length,
                                uint32_t workers, uint32_t part, uint32_t prefix = 0,
                                bool earlyFold = false)
{
    if (!part) return 0;
    if (part == workers) return length;
    if (earlyFold) {
        // Only the penultimate fold has staggered, equally sized worker
        // sets. Assign two cost shares to each early AIV and one to each
        // late AIV, keeping the same row order and completion slots.
        const uint32_t early = workers / 2;
        part += part < early ? part : early;
        workers += early;
    } else if (prefix) {
        --part;
        --workers;
    }
    const uint32_t cost = cumulative[length] - cumulative[prefix];
    const uint32_t target = cumulative[prefix] + (cost * part + workers / 2) / workers;
    uint32_t stop = prefix;
    while (stop < length && cumulative[stop] < target) ++stop;
    return stop;
}

#undef EP64_INLINE
}  // namespace MegaMoeImpl::EP64
