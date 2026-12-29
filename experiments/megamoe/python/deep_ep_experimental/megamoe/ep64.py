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


def check_case(model, bs):
    shape = (model["num_experts"], model["num_shared_experts"], model["num_topk"],
             model["hidden"], model["intermediate_hidden"])
    if (shape != (EXPERTS, 0, TOPK, HIDDEN, INTERMEDIATE) or bs not in (448, 512)
            or model.get("topk_weights_type", 0) != 0):
        raise ValueError("EP64 PackTail requires E640 S0 TopK8 H4096 I1536 BS448/512 and post-GMM2 weights")


class EP64PackTail:
    """Collective SHMEM owner. All forwards are serialized on the creating stream."""

    def __init__(self, group, projections, *, activation_clamp=None):
        import torch
        from deep_ep._native import require_native
        from .api import _extension
        from ._runtime import _MegaRuntime

        if group.size() != WORLD:
            raise ValueError("EP64 requires four hosts with 16 ranks per host")
        self.clamp = normalize_clamp(activation_clamp)
        extension = _extension()
        self.launch = extension._ep64_forward
        self.stream = torch.npu.current_stream()
        self.epoch = 0
        self.projections = []
        shapes = ((2 * INTERMEDIATE, HIDDEN), (HIDDEN, INTERMEDIATE))
        for (records, meta), (n, k) in zip(projections, shapes, strict=True):
            if (records.shape != (LOCAL_EXPERTS, n, k // 128 * 68)
                    or meta.shape != (LOCAL_EXPERTS, n, k // 64, 2)):
                raise ValueError("Expected ten K128 PackTail experts per rank")
            self.projections.extend(torch.from_numpy(v).contiguous().npu() for v in (records, meta))
        self.stats = torch.empty(16, dtype=torch.int32, device="npu")
        self.counts = self.stats[:LOCAL_EXPERTS]
        self.runtime = _MegaRuntime(group, extension.ep64_workspace_bytes, backend="ep64")
        self.address = require_native("EP64").megamoe_workspace_address(self.runtime.native)
        # Every peer must finish zeroing its symmetric heap before the first PUT.
        self.runtime.barrier()

    def forward(self, codes, scales, ids, weights):
        """INT8 codes, FP32 scales, INT32 expert IDs and FP32 weights in, BF16 out."""
        import torch

        self.runtime.ensure_alive()
        if self.stream != torch.npu.current_stream() or torch.npu.is_current_stream_capturing():
            raise RuntimeError("EP64 requires eager execution on the creating stream")
        if self.epoch == 0xffffffff:
            raise RuntimeError("EP64 epochs exhausted, recreate the collective runtime")
        if codes.ndim != 2 or codes.shape[0] not in (448, 512):
            raise ValueError("EP64 requires BS448 or BS512")
        output = torch.empty((len(codes), HIDDEN), dtype=torch.bfloat16, device=self.stats.device)
        self.launch(self.address, self.runtime.capacity, self.epoch + 1, self.clamp,
                    (codes, scales, ids, weights, *self.projections, output, self.stats))
        self.epoch += 1
        return output

    def close(self):
        self.runtime.close()
