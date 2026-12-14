"""CPU SHM all-reduce with post norm, residual add and pre norm."""

import torch


def shm_allreduce_gemma_norm(
    input: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    handle: int = -1,
) -> None:
    """In place on contiguous CPU BF16 [tokens, hidden] tensors.

    input becomes the pre-norm output; residual becomes the residual sum.
    Weights are BF16 [hidden], and handle identifies the SHM group.
    """
    import sgl_kernel  # noqa: F401

    torch.ops.sgl_kernel.shm_allreduce_gemma_norm_cpu(
        input, residual, post_weight, pre_weight, post_eps, pre_eps, handle
    )