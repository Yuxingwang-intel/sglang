"""Gemma 4's attention-output transform fused into the FFN input boundary."""

from functools import partial

import torch

from sglang.kernels.ops.communication.gemma4_cpu import shm_allreduce_gemma_norm
from sglang.srt.layers.layer_boundary.contracts import ReadoutFusion
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layer_boundary.output import OutputTransform
from sglang.srt.layers.layer_boundary.residual.stream import DeclaredSum
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.device import is_shm_available


def _plain_update(update):
    return update.is_plain_add


def _supported_norm(norm):
    return (
        type(norm) is RMSNorm
        and norm.has_weight
        and not norm.cast_x_before_out_mul
        and not norm.fp32_residual
        and norm.override_orig_dtype is None
        and norm.variance_size_override is None
        and norm.weight.device.type == "cpu"
        and norm.weight.dtype == torch.bfloat16
        and norm.weight.is_contiguous()
    )


def _run(post_norm, hidden_states, residual, forward_batch, norm, *, update):
    # The default SHM context is initialized for TP, never an attention-DP subgroup.
    parallel = get_parallel()
    group = parallel.attn_tp_group
    pending = forward_batch.residual_stream.pending
    if (
        pending is None
        or not isinstance(pending.owed, DeclaredSum)
        or pending.owed.group is not SumGroup.ATTN_TP
        or pending.owed.complete_sum is not None
        or not isinstance(hidden_states, torch.Tensor)
        or residual is None
        or not update.is_plain_add
        or not _supported_norm(post_norm)
        or not _supported_norm(norm)
        or group.ranks != parallel.tp_group.ranks
        or not is_shm_available(torch.bfloat16, group.world_size, group.local_size)
        or hidden_states.device.type != "cpu"
        or residual.device.type != "cpu"
        or hidden_states.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or hidden_states.ndim != 2
        or hidden_states.shape != residual.shape
        or hidden_states.shape[1] == 0
        or hidden_states.numel() > (2**31 - 1) // 2
        or hidden_states.shape[1] != post_norm.weight.numel()
        or hidden_states.shape[1] != norm.weight.numel()
        or not hidden_states.is_contiguous()
        or not residual.is_contiguous()
    ):
        return None
    # prepare() consumes the partial and publishes the updated residual. No
    # preserves_residual promise is offered, so auxiliary capture copies first.
    # The kernel checks input/residual/weight overlap before communication.
    output = hidden_states
    residual_out = residual
    shm_allreduce_gemma_norm(
        input=output,
        residual=residual_out,
        post_weight=post_norm.weight,
        pre_weight=norm.weight,
        post_eps=post_norm.variance_epsilon,
        pre_eps=norm.variance_epsilon,
    )
    return output, residual_out


def output_transform(post_norm: RMSNorm) -> OutputTransform:
    return OutputTransform(
        apply=post_norm,
        completing_fusions=(
            ReadoutFusion(
                completes=SumGroup.ATTN_TP,
                run=partial(_run, post_norm),
                reads=True,
                accepts_update=_plain_update,
            ),
        ),
    )