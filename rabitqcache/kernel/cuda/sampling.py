"""
Copyright (c) 2024 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from types import SimpleNamespace
from typing import Tuple, Union, Optional

import torch

from .env import TWILIGHT_CSRC_DIR, TWILIGHT_INCLUDE_DIR


_sampling_module = None


def _top_p_return_mask_fallback(
    probs: torch.Tensor,
    top_p: Union[torch.Tensor, float],
) -> torch.Tensor:
    top_p_val = float(top_p.item()) if isinstance(top_p, torch.Tensor) else float(top_p)
    if probs.is_cuda:
        try:
            from vllm import _custom_ops as ops
            return ops.top_p_mask(probs.float().contiguous(), top_p_val)
        except Exception:
            pass
    sorted_probs, sorted_indices = torch.sort(probs.float(), dim=-1, descending=True)
    cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
    top_p_mask = cumsum_probs <= top_p_val
    top_p_mask[..., 0] = True
    mask = torch.zeros_like(probs, dtype=torch.bool)
    mask.scatter_(dim=-1, index=sorted_indices, src=top_p_mask)
    return mask


def get_sampling_module():

    global _sampling_module
    if _sampling_module is None:
        from flashinfer.jit import (
            has_prebuilt_ops,
            load_cuda_ops,
            FLASHINFER_INCLUDE_DIR,
            FLASHINFER_CSRC_DIR,
        )
        from flashinfer.utils import (
            get_cuda_stream,
            register_custom_op,
        )
        if has_prebuilt_ops:
            from . import _kernels

            module = _kernels
        else:
            module = load_cuda_ops(
                "twilight_sampling",
                sources=[
                    TWILIGHT_CSRC_DIR / "sampling.cu",
                ],
                extra_include_paths=[
                    FLASHINFER_INCLUDE_DIR,
                    FLASHINFER_CSRC_DIR,
                    TWILIGHT_INCLUDE_DIR,
                ],
            )

        # Register ops
        @register_custom_op("flashinfer::top_p_fp16_return_mask", mutates_args=())
        def top_p_fp16_return_mask(
            probs: torch.Tensor,
            maybe_top_p_arr: Optional[torch.Tensor],
            top_p_val: float,
        ) -> torch.Tensor:
            with probs.device as device:
                maybe_top_p_arr = (
                    maybe_top_p_arr if maybe_top_p_arr is not None else None
                )
                mask = torch.zeros_like(probs, dtype=torch.bool)
                module.top_p_fp16_return_mask(
                    probs,
                    mask,
                    maybe_top_p_arr,
                    top_p_val,
                    get_cuda_stream(device),
                )
                return mask

        @register_custom_op("flashinfer::top_p_fp32_return_mask", mutates_args=())
        def top_p_fp32_return_mask(
            probs: torch.Tensor,
            maybe_top_p_arr: Optional[torch.Tensor],
            top_p_val: float,
        ) -> torch.Tensor:
            with probs.device as device:
                maybe_top_p_arr = (
                    maybe_top_p_arr if maybe_top_p_arr is not None else None
                )
                mask = torch.zeros_like(probs, dtype=torch.bool)
                module.top_p_fp32_return_mask(
                    probs,
                    mask,
                    maybe_top_p_arr,
                    top_p_val,
                    get_cuda_stream(device),
                )
                return mask

        # Register the module
        _sampling_module = SimpleNamespace(
            top_p_fp16_return_mask=top_p_fp16_return_mask,
            top_p_fp32_return_mask=top_p_fp32_return_mask,
        )

    return _sampling_module


def _to_tensor_scalar_tuple(x):
    if isinstance(x, torch.Tensor):
        return (x, 0)
    else:
        return (None, x)


def top_p_fp16_return_mask(
    probs: torch.Tensor,
    top_p: Union[torch.Tensor, float],
) -> torch.Tensor:
    try:
        return get_sampling_module().top_p_fp16_return_mask(
            probs, *_to_tensor_scalar_tuple(top_p)
        )
    except ImportError:
        return _top_p_return_mask_fallback(probs, top_p)


def top_p_fp32_return_mask(
    probs: torch.Tensor,
    top_p: Union[torch.Tensor, float],
) -> torch.Tensor:
    try:
        return get_sampling_module().top_p_fp32_return_mask(
            probs, *_to_tensor_scalar_tuple(top_p)
        )
    except ImportError:
        return _top_p_return_mask_fallback(probs, top_p)
