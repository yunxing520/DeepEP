// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#include "runtime/megamoe_session.hpp"
#include "kernels/mega_moe_ep64/layout.hpp"

#include "common/megamoe_combine_config.hpp"
#include <cstdlib>
#include <stdexcept>

#include "host/shmem_host_def.h"
#include "host_device/shmem_common_types.h"

namespace deepep::megamoe {
namespace {

SessionOptions options_for(const std::string& backend)
{
    SessionOptions options;
    options.megamoe = true;
    if (backend == "mte" || backend == "ep32" || backend == "ep64") {
        if (backend == "ep32") options.roce_qps = 1U + 28U;  // Native decode QP1..28, QP0 for SHMEM
        if (backend == "ep64") {
            options.udma = true;
            options.udma_ranks_per_host = MegaMoeImpl::EP64::Lanes;
            options.dedicated_peer_qps = MegaMoeImpl::EP64::Hosts;
            options.roce_qps = 1U + MegaMoeImpl::EP64::Stripes;
        }
        options.maximum_bytes = 1ULL << 30;
        return options;
    }
    if (backend != "urma") throw std::invalid_argument("MegaMoE backend must be mte, urma, ep32 or ep64");

    options.udma = true;
    options.maximum_bytes = 32ULL << 30;
    options.required_peer_transports = ACLSHMEM_TRANSPORT_MTE | ACLSHMEM_TRANSPORT_UDMA;
    options.dedicated_peer_qps = 1;

    // This is an internal A/B switch for the resource smoke test.  Production
    // MegaMoE keeps one QP per peer; setting it to elastic selects the existing
    // shared-jetty UDMA allocation without changing the Python API.
    const char* resource_mode = std::getenv("DEEPEP_MEGAMOE_RESOURCE_MODE");
    if (resource_mode != nullptr && resource_mode[0] != '\0') {
        const std::string mode(resource_mode);
        if (mode == "elastic") {
            options.dedicated_peer_qps = 0;
        } else if (mode != "dedicated") {
            throw std::invalid_argument("DEEPEP_MEGAMOE_RESOURCE_MODE must be dedicated or elastic");
        }
    }
    return options;
}

}  // namespace

std::unique_ptr<Session> create_runtime(int rank, int size, uint64_t bytes, const std::string& endpoint,
                                        unsigned timeout, const std::string& backend)
{
    if ((backend == "ep32" && size != 32) || (backend == "ep64" && size != 64))
        throw std::invalid_argument("MegaMoE RoCE backend and rank count disagree");
    return std::make_unique<Session>(rank, size, bytes, endpoint, timeout, options_for(backend));
}

}  // namespace deepep::megamoe
