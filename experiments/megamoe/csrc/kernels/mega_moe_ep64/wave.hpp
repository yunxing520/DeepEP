#pragma once

#include "source_plan.hpp"

namespace MegaMoeImpl::EP64 {
// One writer per cache line, one generation per graph replay. Readers
// never reset a signal. The producer fences its DMA before publishing.
struct Wave {
    GM_ADDR base = nullptr;
    uint32_t epoch = 0, index = 0;

    // The two tail phases own disjoint, M16-aligned spans in bank 1.
    __aicore__ inline uint32_t bank() const { return index == 0 ? 0 : 1; }

    __aicore__ inline bool independent() const { return DownPhases == 3 && index != 0; }

    __aicore__ inline void publish(uint32_t region, uint32_t slot) const
    {
        WriteGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(base + region + slot * Line), epoch);
    }

#ifdef __DAV_C310_CUBE__
    __aicore__ inline void publishTile(uint32_t job, const ProjectionJob& tile) const
    {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
        const uint32_t slot = index * ColumnSlots + job;
        // Parallel subgroups acknowledge their own contiguous columns.
        // All edges point to earlier jobs, including across core 27.
        if (job % ColumnGroup == ColumnGroup - 1)
            for (uint32_t col = 1; col < ColumnGroup; ++col)
                wait(ColumnReady, slot - col);
        if (job % DownColumns != DownColumns - 1) {
            publish(ColumnReady, slot);
            return;
        }
        for (uint32_t col = ColumnGroup; col < DownColumns; col += ColumnGroup)
            wait(ColumnReady, slot - col);
        for (uint32_t row = tile.row; row < tile.row + tile.count; row += SectorRows)
            publish(RowReady, (bank() * WaveRows + row) / SectorRows);
    }
#endif

    __aicore__ inline void wait(uint32_t region, uint32_t slot) const
    {
        auto* flag = reinterpret_cast<__gm__ uint32_t*>(base + region + slot * Line);
        if (asc_load_dev(flag) == epoch) return;
        const auto begin = AscendC::GetSystemCycle();
        while (asc_load_dev(flag) != epoch) {
            if (AscendC::GetSystemCycle() - begin > MEGAMOE_ROCE_WAIT_TIMEOUT_CYCLES) trap();
        }
    }

    __aicore__ inline SourceSpan span(uint32_t group, uint32_t expert) const
    {
        auto* ptr = reinterpret_cast<__gm__ uint64_t*>(base + WavePlans + group * 256);
        return SourceSpan::unpack(asc_load_dev(ptr + expert));
    }

    __aicore__ inline uint32_t pairIndex(uint32_t group, uint32_t job) const
    {
        return group * MaxGroupPairs + job;
    }

    __aicore__ inline void publishPair(uint32_t pair) const
    {
        if (pair % PairGroup == PairGroup - 1)
            for (uint32_t col = 1; col < PairGroup; ++col) wait(PairReady, pair - col);
        publish(PairReady, pair);
    }

    __aicore__ inline void waitHidden(uint32_t group, SourceSpan span, const ProjectionJob& tile) const
    {
        if (tile.row >= span.row + span.count || tile.row + tile.count <= span.row) return;
        const auto parts = (span.count + PairRows - 1) / PairRows;
        // Start at the tile containing the first requested M16 block.
        const auto skip = tile.row > span.row ? (tile.row - span.row) / 16 : 0U;
        const auto blocks = (span.count + 15) / 16;
        const auto first = ((skip + 1) * parts - 1) / blocks;
        for (uint32_t p = first; p < parts; ++p) {
            if (span.row + tileStart(span.count, parts, p) >= tile.row + tile.count) break;
            const auto pair = pairIndex(group, span.firstPair + p * PairColumns);
            for (uint32_t col = PairGroup - 1; col < PairColumns; col += PairGroup)
                wait(PairReady, pair + col);
        }
    }
};

constexpr uint32_t LaunchCredit = 10, DrainedCredit = 11;
constexpr uint32_t MaxWaveTiles = (Rows / PairRows + 2 * Experts) * PairColumns;
static_assert(!HostFold || MaxWaveTiles <= 21 * Cubes);
static_assert(!HostFold || (Rows / 256 + 2 * Experts) * (H / Rotation) <= 32 * Cubes);

// Visit both source groups on one continuous FC1 credit sequence. AIC
// and AIV0 make identical decisions from the immutable expert spans.
template<bool First, uint32_t TileRows>
struct WaveCursor {
    Wave wave;
    uint32_t part = 0, position = 0, begin = 0, pair = 0;
    uint64_t order = 0;

    uint32_t otherPair = InvalidSlot;
    bool shortConsumed = false;
    bool tailAvailable = false;

    __aicore__ inline bool next(uint32_t job, ProjectionJob& tile)
    {
        constexpr uint32_t columns = First ? PairColumns : H / Rotation;
        const bool single = wave.independent();
        while (part < (single ? 1U : 2U)) {
            const uint32_t group = single ? wave.index + 1 : 2 * wave.index + part;
            const bool middle = single && group == 2;
            if (!position) {
                wave.wait(GroupReady, group);
                if (middle) {
                    auto* plan = reinterpret_cast<__gm__ uint64_t*>(wave.base + WavePlans + group * 256);
                    order = asc_load_dev(plan + Experts);
                }
            }
            const uint32_t expert = middle ? (order >> (position * 4)) & 15U : position;
            const auto current = wave.span(group, expert);
            uint32_t rows = current.count;
            SourceSpan partner{};
            bool join = false;
            uint32_t source = group;
            SourceSpan selected = current;
            uint32_t local = job - begin;
            otherPair = InvalidSlot;
            // The last two waves share a bank. When both short spans
            // fit a pair, execute the full tile once in the middle wave.
            // The last-wave gather runs independently on the odd AIVs.
            if (single && rows && rows <= PairRows && FuseTailRows) {
                if (group == 3 || rows <= FuseTailRows) {
                    if (group == 2 && !tailAvailable) {
                        wave.wait(GroupReady, 3);
                        tailAvailable = true;
                    }
                    partner = wave.span(group ^ 1U, expert);
                    const auto earlier = group == 2 ? current : partner;
                    const auto later = group == 2 ? partner : current;
                    if (earlier.count && later.count && earlier.count <= FuseTailRows &&
                        earlier.count + later.count <= PairRows && later.row == earlier.row + earlier.count) {
                        join = group == 2;
                        rows = join ? earlier.count + later.count : 0;
                        if (First && join)
                            otherPair = wave.pairIndex(3, later.firstPair + job % columns);
                    }
                }
            }
            if constexpr (First) {
                // Start the long experts immediately. On the second pass
                // fold short P99 tails into their partner when they fit.
                if (!single && !part && rows <= ShortRows) rows = 0;
                if (part) {
                    partner = wave.span(group - 1, expert);
                    if (!shortConsumed && partner.count && partner.count <= ShortRows) {
                        if (rows && current.row == partner.row + partner.count &&
                            partner.count + rows <= PairRows) {
                            selected = partner;
                            rows += partner.count;
                            source = group - 1;
                            otherPair = wave.pairIndex(group, current.firstPair + job % columns);
                        } else if (local < columns) {
                            selected = partner;
                            rows = partner.count;
                            source = group - 1;
                        } else {
                            shortConsumed = true;
                            begin += columns;
                            local -= columns;
                        }
                    }
                }
            } else if (!single) {
                partner = wave.span(group ^ 1U, expert);
                const auto earlier = part ? partner : current;
                const auto later = part ? current : partner;
                // Both sources can share a weight load when their spans fit
                // one tile. The fold producers still publish small packets.
                join = contiguous(earlier, later);
                if (join) rows = part ? 0 : partner.row + partner.count - current.row;
            }
            const auto parts = (rows + TileRows - 1) / TileRows;
            const auto jobs = parts * columns;
            if (local < jobs) {
                const auto block = local / columns;
                const auto start = tileStart(rows, parts, block);
                const auto stop = tileStart(rows, parts, block + 1);
                tile = {expert, selected.row + start, stop - start, job % columns * Rotation};
                if constexpr (First) {
                    pair = wave.pairIndex(source, selected.firstPair + local);
                } else {
                    wave.waitHidden(group, current, tile);
                    if (join) wave.waitHidden(group + 1, partner, tile);
                }
                return true;
            }
            shortConsumed = false;
            begin += jobs;
            if (++position == Experts) {
                position = 0;
                ++part;
            }
        }
        return false;
    }
};
}  // namespace MegaMoeImpl::EP64
