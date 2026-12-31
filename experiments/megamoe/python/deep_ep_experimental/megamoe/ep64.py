"""Single-launch Case 4 on four 16-rank Ascend 950 hosts."""

from .numerics import normalize_clamp


HOSTS = 4
LOCAL = 16
WORLD = HOSTS * LOCAL
EXPERTS = 640
LOCAL_EXPERTS = EXPERTS // WORLD
TOPK = 8
HIDDEN = 4096
INTERMEDIATE = 1536
BATCHES = (4, 10, 60, 448, 512)
SWEEP_BATCHES = (*range(1, 17), *range(24, 513, 8))
REPLICA_BATCHES = tuple(sorted(set(BATCHES) | set(SWEEP_BATCHES)))


def check_case(model, bs):
    shape = (model["num_experts"], model["num_shared_experts"], model["num_topk"],
             model["hidden"], model["intermediate_hidden"])
    if (shape != (EXPERTS, 0, TOPK, HIDDEN, INTERMEDIATE) or bs not in BATCHES
            or model.get("topk_weights_type", 0) != 0):
        raise ValueError("EP64 MXFP4 requires E640 S0 TopK8 H4096 I1536 BS4/10/60/448/512 and post-GMM2 weights")


class EP64MXFP4:
    """Collective SHMEM owner. All forwards are serialized on the creating stream."""

    def __init__(self, group, projections, *, activation_clamp=None, redundant_experts=0, host_fold=None):
        import torch
        from deep_ep._native import require_native
        from .api import _extension
        from ._runtime import _MegaRuntime

        if group.size() != WORLD:
            raise ValueError("EP64 requires four hosts with 16 ranks per host")
        if redundant_experts not in (0, 1):
            raise ValueError("EP64 supports zero or one replica per rank")
        if host_fold and not redundant_experts:
            raise ValueError("EP64 host folding requires the 10+1 layout")
        # The native launcher uses the host-fold path from BS448 onwards.
        self.host_fold = bool(redundant_experts) if host_fold is None else host_fold
        self.batches = REPLICA_BATCHES if redundant_experts else BATCHES
        slots = LOCAL_EXPERTS + redundant_experts
        self.clamp = normalize_clamp(activation_clamp)
        extension = _extension()
        self.launch = extension._ep64_mxfp4_forward
        self.stream = torch.npu.current_stream()
        self.epoch = 0
        self.projections = []
        shapes = ((2 * INTERMEDIATE, HIDDEN), (HIDDEN, INTERMEDIATE))
        for (records, meta), (n, k) in zip(projections, shapes, strict=True):
            if (records.shape != (slots, n, k // 2)
                    or meta.shape != (slots, n, k // 32)):
                raise ValueError(f"Expected {slots} E2M1/UE8M0 expert slots per rank")
            self.projections.extend(torch.as_tensor(v).contiguous().npu() for v in (records, meta))
        self.stats = torch.empty(16, dtype=torch.int32, device="npu")
        self.counts = self.stats[:slots]
        capacity = extension.ep64_replica_workspace_bytes if redundant_experts else extension.ep64_workspace_bytes
        self.runtime = _MegaRuntime(group, capacity, backend="ep64")
        self.address = require_native("EP64").megamoe_workspace_address(self.runtime.native)
        # Every peer must finish zeroing its symmetric heap before the first PUT.
        self.runtime.barrier()

    def forward(self, x, x_scale, ids, weights, *, trace_buffer=None):
        """Dispatch H256 E2M1 codes and UE8M0 scales using rank-major physical slot IDs."""
        import torch

        self.runtime.ensure_alive()
        if self.stream != torch.npu.current_stream():
            raise RuntimeError("EP64 requires the creating stream")
        if torch.npu.is_current_stream_capturing() and len(self.counts) == LOCAL_EXPERTS:
            raise RuntimeError("Graph capture requires the EP64 device-side generation counter")
        if self.epoch == 0xffffffff:
            raise RuntimeError("EP64 epochs exhausted, recreate the collective runtime")
        if x.ndim != 2 or x.shape[0] not in self.batches:
            raise ValueError(f"Unsupported EP64 batch size for this expert layout, expected one of {self.batches}")
        if x.dtype == getattr(torch, "float4_e2m1fn_x2", None):
            x = x.view(torch.uint8)
        if x_scale.dtype == getattr(torch, "float8_e8m0fnu", None):
            x_scale = x_scale.view(torch.uint8)
        if (x.dtype != torch.uint8 or x.shape[1] != HIDDEN // 2 or not x.is_contiguous()
                or x_scale.dtype != torch.uint8 or x_scale.shape != (len(x), HIDDEN // 32)
                or not x_scale.is_contiguous()):
            raise ValueError("Expected contiguous H256 E2M1 [B,2048] and UE8M0 [B,128] byte tensors")
        output = torch.empty((len(x), HIDDEN), dtype=torch.bfloat16, device=self.stats.device)
        stats = self.stats if trace_buffer is None else trace_buffer
        self.launch(self.address, self.runtime.capacity, self.epoch + 1, self.clamp,
                    (x, x_scale, ids, weights, *self.projections, output, stats), self.host_fold)
        self.epoch += 1
        return output

    def close(self):
        self.runtime.close()
