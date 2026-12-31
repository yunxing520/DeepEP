// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "forward.hpp"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "csrc_ep32/forward.hpp"
#include "kernels/mega_moe_ep64/layout.hpp"
#include "common/megamoe_combine_config.hpp"
#include "jit/mega_moe_jit.hpp"
#include "shmem.h"
#include "kernels/mega_moe_common/common/ascend_timer_v2.hpp"
#include "kernels/mega_moe_common/common/mega_moe_constants.hpp"

namespace py = pybind11;

namespace {
void Ep64Forward(uint64_t address, uint64_t capacity, uint32_t epoch, float clamp,
                 const std::array<torch::Tensor, 10>& tensors, bool host_fold)
{
    using namespace deepep::megamoe;
    const int64_t slots = tensors[4].size(0);
    TORCH_CHECK(slots == 10 || slots == 11, "Expected 10 primary experts and optionally one replica");
    TORCH_CHECK(!host_fold || slots == 11, "EP64 host folding requires the 10+1 layout");
    const auto bytes = slots == 11 ? MegaMoeImpl::EP64::ReplicaWorkspaceBytes : MegaMoeImpl::EP64::WorkspaceBytes;
    TORCH_CHECK(address && address % 512 == 0 && capacity >= bytes && epoch != 0,
                "EP64 requires a 512-byte aligned SHMEM workspace of at least ", bytes, " bytes and a nonzero epoch");
    TORCH_CHECK(aclshmem_n_pes() == 64, "EP64 requires 64 SHMEM PEs");
    const auto stream = c10_npu::getCurrentNPUStream();
    std::array<void*, 10> pointers{};
    auto check = [&](size_t index, at::ScalarType dtype, at::IntArrayRef shape) {
        const auto& t = tensors[index];
        CheckTensor(t, shape.size(), "EP64 tensor");
        TORCH_CHECK(t.device().index() == stream.device_index() && t.scalar_type() == dtype &&
                        t.sizes() == shape && reinterpret_cast<uintptr_t>(t.data_ptr()) % 32 == 0,
                    "Invalid EP64 tensor at index ", index, ", expected ", dtype, " ", shape, " on current NPU");
        pointers[index] = t.data_ptr();
    };
    const auto batch = tensors[0].size(0);
    const bool original_batch = batch == 4 || batch == 10 || batch == 60 || batch == 448 || batch == 512;
    const bool sweep_batch = batch > 0 && batch <= MegaMoeImpl::EP64::MaxBatch &&
                             (batch <= 16 || batch % MegaMoeImpl::EP64::Stripes == 0);
    TORCH_CHECK(original_batch || (slots == 11 && sweep_batch),
                "EP64 supports BS4/10/60/448/512, plus BS1-16 and multiples of 8 to 512 for 10+1");
    check(0, at::kByte, {batch, MegaMoeImpl::EP64::CodeBytes});
    check(1, at::kByte, {batch, MegaMoeImpl::EP64::ScaleBytes});
    check(2, at::kInt, {batch, 8});
    check(3, at::kFloat, {batch, 8});
    check(4, at::kByte, {slots, 3072, 4096 / 2});
    check(5, at::kByte, {slots, 3072, 4096 / 32});
    check(6, at::kByte, {slots, 4096, 1536 / 2});
    check(7, at::kByte, {slots, 4096, 1536 / 32});
    check(8, at::kBFloat16, {batch, 4096});
    const bool trace = tensors[9].numel() != 16;
    const uint32_t words = tensors[9].numel() == 16 + 84 * 256 * 2 ? 256 :
                           tensors[9].numel() == 16 + 84 * 128 * 2 ? 128 : 24;
    check(9, at::kInt, {trace ? 16 + 84 * words * 2 : 16});
    if (epoch == 1) {
        if (host_fold) {
            const int first = aclshmem_my_pe() / 16 * 16;
            for (int peer = first; peer < first + 16; ++peer) {
                TORCH_CHECK(aclshmem_ptr(reinterpret_cast<void*>(address), peer),
                            "EP64 host folding requires local peer access for rank ", peer);
            }
        }
        const auto platform = GetPlatformInfo();
        TORCH_CHECK(platform.block_dim == 28 && platform.aiv == 56 && platform.ub >= 248U * 1024U,
                    "EP64 MXFP4 requires 28 AIC / 56 AIV and 248 KiB UB");
    }
    launch_ep64_jit(stream.stream(), reinterpret_cast<void*>(address), pointers, aclshmem_my_pe(),
                    batch, epoch, clamp, shmemx_get_ffts_config(), slots == 11, trace, words, host_fold && batch >= 448);
}
}  // namespace

PYBIND11_MODULE(_C, module)
{
    using deepep::megamoe::Plan;
    module.attr("ep64_workspace_bytes") = MegaMoeImpl::EP64::WorkspaceBytes;
    module.attr("ep64_replica_workspace_bytes") = MegaMoeImpl::EP64::ReplicaWorkspaceBytes;
    module.def("_ep64_mxfp4_forward", &Ep64Forward, py::arg("address"), py::arg("capacity"), py::arg("epoch"),
               py::arg("clamp"), py::arg("tensors"), py::arg("host_fold") = false);
    module.def("_ep64_clock", [](uint64_t address, uint64_t capacity, torch::Tensor samples, uint32_t pass) {
        using namespace deepep::megamoe;
        const auto stream = c10_npu::getCurrentNPUStream();
        CheckTensor(samples, 3, "EP64 clock samples");
        TORCH_CHECK(address && address % 512 == 0 && capacity >= MegaMoeImpl::EP64::ReplicaWorkspaceBytes &&
                        aclshmem_n_pes() == 64 && samples.device().index() == stream.device_index() &&
                        samples.scalar_type() == at::kLong && samples.sizes() == at::IntArrayRef({64, 64, 2}),
                    "EP64 clock calibration requires the replica workspace and int64 [64,64,2] samples");
        launch_ep64_clock(stream.stream(), reinterpret_cast<void*>(address), samples.data_ptr(), aclshmem_my_pe(),
                          pass, shmemx_get_ffts_config());
    });
    module.attr("api_protocol") = 19;
    module.attr("packtail_inbox_bytes") = deepep::megamoe_ep32::kPackTailInboxBytes;
    module.attr("ep32_protocol") = deepep::megamoe_ep32::kProtocol;
    module.def("_ep32_native_bytes", &deepep::megamoe_ep32::native_bytes);
    module.def("_ep32_fixed_batch", &deepep::megamoe_ep32::FixedBatch);
    // Older Python calls this with four arguments. Reject it before creating the SHMEM runtime.
    module.def("_ep32_layout", [](int64_t experts, int64_t tokens, int64_t topk, int64_t hidden, uint32_t protocol) {
        TORCH_CHECK(protocol == deepep::megamoe_ep32::kProtocol,
                    "MegaMoE EP32 protocol mismatch; reinstall the complete wheel");
        return deepep::megamoe_ep32::layout(experts, tokens, topk, hidden);
    }, py::arg("experts"), py::arg("tokens"), py::arg("topk"), py::arg("hidden"), py::arg("protocol") = 0);
    module.attr("combine_reduce_version") = deepep::megamoe_config::PROTOCOL;
    module.attr("combine_qps") = deepep::megamoe_config::COMBINE_QPS;
    module.attr("dispatch_qps") = deepep::megamoe_config::DISPATCH_QPS;
    module.attr("dispatch_workers") = deepep::megamoe_config::DISPATCH_WORKERS;
    module.attr("jit_enabled") = true;
    module.def("init_megamoe_jit", &deepep::megamoe::init_mega_moe_jit, py::arg("package_root"),
               py::arg("ascend_home") = "");
    module.attr("small_batch_max_tokens") = MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS;
    module.def("buffer_size", &deepep::megamoe::buffer_size, py::arg("world"), py::arg("experts"), py::arg("tokens"),
               py::arg("topk"), py::arg("hidden"), py::arg("backend") = "mte", py::arg("topk_weights_type") = 0);
    module.def("allocate_timer", &deepep::megamoe::allocate_timer, py::arg("example"), py::arg("backend") = "mte");
    module.def("copy_prepared_storage", &deepep::megamoe::copy_prepared_storage, py::arg("dst"), py::arg("src"));
    py::class_<Plan>(module, "Plan")
        .def(py::init<torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, bool, int64_t, int64_t, uint64_t,
                      uint64_t, int64_t, const std::string&, int64_t, int64_t, uint32_t, Plan*, bool>(),
             py::arg("example"), py::arg("intermediate"), py::arg("topk"), py::arg("experts"), py::arg("world"),
             py::arg("max_tokens"), py::arg("is_a8w4"), py::arg("shared_experts"), py::arg("ranks_per_node"),
             py::arg("ffts"), py::arg("symmetric_address"), py::arg("symmetric_bytes"), py::arg("backend") = "mte", py::arg("topk_weights_type") = 0,
             py::arg("private_offset") = 0, py::arg("domain") = 0, py::arg("base_plan") = nullptr,
             py::arg("balanced_packtail") = false)
        .def("forward", &Plan::forward, py::arg("x"), py::arg("x_scales"), py::arg("topk_ids"), py::arg("topk_weights"),
             py::arg("weight1"), py::arg("weight2"), py::arg("weight_scales1"), py::arg("weight_scales2"),
             py::arg("timer"), py::arg("shared_weight1"), py::arg("shared_weight2"), py::arg("shared_weight_scales1"),
             py::arg("shared_weight_scales2"), py::arg("out"), py::arg("generation") = 0,
             py::arg("activation_clamp") = std::numeric_limits<float>::max(), py::arg("routed_table") = py::none(),
             py::arg("shared_table") = py::none(), py::arg("shared_is_nz") = false, py::arg("cumulative") = py::none(),
             py::arg("liquid") = false)
        .def_property_readonly("native_enabled", &Plan::native_enabled)
        .def_property_readonly("ep32_variant", &Plan::ep32_variant)
        .def("ep32_drain", &Plan::ep32_drain)
        .def("ep32_clear", &Plan::ep32_clear)
        .def_property_readonly("effective_wave", &Plan::effective_wave)
        .def_property_readonly("bf16_decode_active", [](const Plan& plan) { return plan.bf16_decode_active(); })
        .def_property_readonly("bf16_bs96_active", [](const Plan& plan) { return plan.bf16_decode_active(96); })
        .def_property_readonly("workspace_bytes", &Plan::workspace_bytes);
    module.def("ffts_config", [] { return shmemx_get_ffts_config(); });
    module.attr("timer_numel") = AscendTimer::TOTAL_BUFFER_SIZE;
#ifdef DEEPEP_MEGAMOE_TIMER
    module.attr("timer_enabled") = true;
#else
    module.attr("timer_enabled") = false;
#endif
}
