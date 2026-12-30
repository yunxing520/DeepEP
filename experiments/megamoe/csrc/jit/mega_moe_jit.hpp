// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

// Runtime MegaMoE device compilation. The wheel no longer carries prebuilt
// MegaMoE device libraries: every variant is compiled through DeepJIT from the
// kernel sources bundled under deep_ep/_kernel_src, and each binary also
// publishes its SuperKernel bind record.
#pragma once

#include "csrc_ep32/direct96.hpp"
#include <array>
#include <cstdint>
#include <string>

namespace MegaMoeUrma {
struct Arguments;
}

namespace deepep::megamoe {

struct MteLaunchArgs;

// Called once from Python after the extension is imported. `package_root` is
// the deep_ep package directory that owns `_kernel_src`; `ascend_home` may be
// empty, in which case the active CANN installation is discovered.
void init_mega_moe_jit(const std::string& package_root, const std::string& ascend_home);

void launch_mega_moe_jit(uint32_t block_dim, uint32_t ub_bytes, void* stream, const MteLaunchArgs& args);
void launch_ep64_clock(void* stream, void* base, void* samples, uint32_t rank, uint32_t pass, uint64_t ffts);
void launch_ep64_jit(void* stream, void* base, const std::array<void*, 10>& tensors,
                     uint32_t rank, uint32_t batch, uint32_t epoch, float clamp, uint64_t ffts, bool replica, bool trace,
                     uint32_t words, bool host_fold);
void drain_ep32_jit(uint32_t ub_bytes, void* stream, uint32_t peer);
struct Ep32Geometry {
    uint32_t experts, topk, h, intermediate, shared;
    bool fp8;
    megamoe_ep32::DecodePlan plan;
    bool liquid = false;
    uint32_t batch = 96;
    bool packTail = false;
    bool tokenInt8 = false;
    bool balancedPackTail = false;
};
std::string launch_ep32_jit(uint32_t block_dim, uint32_t ub_bytes, void* stream, const MteLaunchArgs& args,
                     bool small_batch, bool int64_ids, bool tiled, bool cumulative,
                     const Ep32Geometry& geometry);
void launch_mega_moe_urma_jit(uint32_t block_dim, uint32_t ub_bytes, void* stream,
                              const MegaMoeUrma::Arguments* args);

}  // namespace deepep::megamoe
