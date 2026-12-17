# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from typing import Optional

import torch
from torch import Tensor
from torch.distributed import ProcessGroup, all_gather, broadcast_object_list, get_process_group_ranks, get_world_size
from torch.distributed.utils import _verify_param_shape_across_processes

from lyra_2._ext.imaginaire.utils import distributed


def split_inputs_cp(x: Tensor, seq_dim: int, cp_group: ProcessGroup) -> Tensor:
    """
    Split input tensor along the sequence dimension for context parallelism.

    This function divides the input tensor into equal parts along the specified
    sequence dimension, based on the number of ranks in the context parallelism group.
    It then selects the part corresponding to the current rank.

    Args:
        x: Input tensor to be split.
        seq_dim: The dimension along which to split the input (sequence dimension).
        cp_group: The process group for context parallelism.

    Returns:
        A slice of the input tensor corresponding to the current rank.

    Raises:
        AssertionError: If the sequence dimension is not divisible by the number of ranks.
    """
    cp_ranks = get_process_group_ranks(cp_group)
    cp_size = len(cp_ranks)

    assert x.shape[seq_dim] % cp_size == 0, f"{x.shape[seq_dim]} cannot divide cp_size {cp_size}"
    x = x.view(*x.shape[:seq_dim], cp_size, x.shape[seq_dim] // cp_size, *x.shape[(seq_dim + 1) :])
    seq_idx = torch.tensor([cp_group.rank()], device=x.device)
    x = x.index_select(seq_dim, seq_idx)
    # Note that the new sequence length is the original sequence length / cp_size
    x = x.view(*x.shape[:seq_dim], -1, *x.shape[(seq_dim + 2) :])
    return x


def cat_outputs_cp(x: Tensor, seq_dim: int, cp_group: ProcessGroup) -> Tensor:
    """
    Concatenate outputs from different ranks in the checkpoint parallelism group.

    This function gathers tensors from all ranks in the checkpoint parallelism group
    and concatenates them along the specified sequence dimension.

    Args:
        x: Input tensor to be concatenated.
        seq_dim: The dimension along which to concatenate the tensors (sequence dimension).
        cp_group: The process group for checkpoint parallelism.

    Returns:
        A tensor that is the concatenation of tensors from all ranks in the cp_group.

    Raises:
        RuntimeError: If the gather operation fails.
    """
    # Get the world size (number of processes in the group)
    world_size = get_world_size(cp_group)

    # Create a list to store tensors from all ranks
    gathered_tensors = [torch.zeros_like(x) for _ in range(world_size)]

    # Gather tensors from all ranks
    try:
        all_gather(gathered_tensors, x, group=cp_group)
    except RuntimeError as e:
        raise RuntimeError(f"Failed to gather tensors: {e}")

    # Concatenate the gathered tensors along the specified dimension
    return torch.cat(gathered_tensors, dim=seq_dim)


def cat_outputs_cp_with_grad(x: Tensor, seq_dim: int, cp_group: ProcessGroup) -> Tensor:
    """
    Concatenate outputs from different ranks in the context parallelism group.

    This function gathers tensors from all ranks in the checkpoint parallelism group
    and concatenates them along the specified sequence dimension.

    It retains computational graph locally for each rank by replacing the portion of the tensor with original output.

    Args:
        x: Input tensor to be concatenated.
        seq_dim: The dimension along which to concatenate the tensors (sequence dimension).
        cp_group: The process group for checkpoint parallelism.

    Returns:
        A tensor that is the concatenation of tensors from all ranks in the cp_group.

    Raises:
        RuntimeError: If the gather operation fails.
    """
    # Get the world size (number of processes in the group)
    cp_size = cp_group.size()
    assert cp_size > 0, "cp_size should be greater than 0"

    # Create a list to store tensors from all ranks
    gathered_tensors = [torch.zeros_like(x) for _ in range(cp_size)]

    # Gather tensors from all ranks
    try:
        all_gather(gathered_tensors, x, group=cp_group)
    except RuntimeError as e:
        raise RuntimeError(f"Failed to gather tensors: {e}")

    rank = cp_group.rank()
    gathered_tensors[rank] = x
    # Concatenate the gathered tensors along the specified dimension
    return torch.cat(gathered_tensors, dim=seq_dim)


def robust_broadcast(tensor: torch.Tensor, src: int, pg: ProcessGroup, is_check_shape: bool = False) -> torch.Tensor:
    """
    Perform a robust broadcast operation that works regardless of tensor shapes on different ranks.

    Args:
        tensor (torch.Tensor): The tensor to broadcast (on src rank) or receive (on other ranks).
        src (int): The source rank for the broadcast. Defaults to 0.

    Returns:
        torch.Tensor: The broadcasted tensor on all ranks.
    """
    # First, broadcast the shape of the tensor
    if distributed.get_rank() == src:
        shape = torch.tensor(tensor.shape, dtype=torch.long).cuda()
    else:
        shape = torch.empty(tensor.dim(), dtype=torch.long).cuda()
    if is_check_shape:
        _verify_param_shape_across_processes(pg, [shape])
    torch.distributed.broadcast(shape, src, group=pg)

    # Resize the tensor on non-src ranks if necessary
    if distributed.get_rank() != src:
        tensor = tensor.new_empty(shape.tolist()).type_as(tensor)

    # Now broadcast the tensor data
    torch.distributed.broadcast(tensor, src, group=pg)

    return tensor


def broadcast(
    item: torch.Tensor | str | None, process_group: Optional[ProcessGroup] = None
) -> torch.Tensor | str | None:
    """
    Broadcast the item from the minimum rank in the specified group(s).
    """
    if process_group is None:
        return item

    min_rank = min(get_process_group_ranks(process_group))
    if isinstance(item, torch.Tensor):  # assume the device is cuda
        item = robust_broadcast(item, min_rank, process_group)
    elif item is not None:
        broadcastable_list = [item]
        broadcast_object_list(broadcastable_list, min_rank, group=process_group)
        item = broadcastable_list[0]
    return item


def broadcast_split_tensor(
    tensor: torch.Tensor,
    seq_dim: int,
    process_group: Optional[ProcessGroup] = None,
) -> torch.Tensor:
    """
    Broadcast the tensor from the minimum rank in the specified group(s).
    """
    if tensor is None:
        return tensor
    min_rank = min(get_process_group_ranks(process_group))
    tensor = robust_broadcast(tensor, min_rank, process_group)
    return split_inputs_cp(tensor, seq_dim, process_group)


# ---------------------------------------------------------------------------
# Ulysses(all-to-all) CP용 유틸 (추가)
# TransformerEngine CP는 GPU당 토큰 수가 짝수여야 해서(전체가 cp_size*2로 나누어떨어져야 함)
# 38,246 토큰(832x480)에서는 CP2/CP4 모두 불가 → 토큰을 균등하지 않게 나누고,
# 어텐션만 all-to-all로 "토큰 분할 → 헤드 분할"로 바꿔 전체 토큰에 대해 계산한다.
# 수학적으로 일반 어텐션과 동일(패딩/마스크 없음). 추론 전용(autograd 미지원).
# ---------------------------------------------------------------------------
def cp_split_sizes(n: int, cp_size: int) -> list:
    """n개 토큰을 cp_size개로 최대한 균등하게 나눈 크기 (앞 rank가 1개씩 더 가짐)."""
    base, rem = divmod(n, cp_size)
    return [base + (1 if r < rem else 0) for r in range(cp_size)]


def split_inputs_cp_uneven(x: Tensor, seq_dim: int, cp_group: ProcessGroup) -> Tensor:
    """나누어떨어지지 않아도 되는 split_inputs_cp."""
    sizes = cp_split_sizes(x.shape[seq_dim], cp_group.size())
    return torch.split(x, sizes, dim=seq_dim)[cp_group.rank()].contiguous()


def cat_outputs_cp_uneven(x: Tensor, seq_dim: int, total_len: int, cp_group: ProcessGroup) -> Tensor:
    """split_inputs_cp_uneven의 역: 모든 rank의 조각을 모아 원래 순서로 이어붙인다."""
    cp_size = cp_group.size()
    sizes = cp_split_sizes(total_len, cp_size)
    max_len = max(sizes)
    xt = x.movedim(seq_dim, 0)
    if xt.shape[0] < max_len:  # NCCL all_gather는 크기가 같아야 하므로 패딩
        pad = xt.new_zeros((max_len - xt.shape[0], *xt.shape[1:]))
        xt = torch.cat([xt, pad], dim=0)
    xt = xt.contiguous()
    gathered = [torch.empty_like(xt) for _ in range(cp_size)]
    all_gather(gathered, xt, group=cp_group)
    gathered[cp_group.rank()] = x.movedim(seq_dim, 0)  # 자기 조각은 원본 사용
    out = torch.cat([g[:s] for g, s in zip(gathered, sizes)], dim=0)
    return out.movedim(0, seq_dim)


def ulysses_seq_to_head(x: Tensor, total_len: int, cp_group: ProcessGroup) -> Tensor:
    """[B, s_local, H, D] (토큰 분할) → [B, L, H/cp, D] (헤드 분할). rank j는 헤드 j번째 묶음을 받는다."""
    cp_size = cp_group.size()
    B, s, H, D = x.shape
    assert H % cp_size == 0, f"num_heads {H} must be divisible by cp_size {cp_size}"
    h = H // cp_size
    sizes = cp_split_sizes(total_len, cp_size)
    # [B, s, cp, h, D] -> [cp, s, B, h, D] -> [cp*s, B, h, D]
    inp = x.reshape(B, s, cp_size, h, D).permute(2, 1, 0, 3, 4).contiguous().reshape(cp_size * s, B, h, D)
    out = torch.empty((total_len, B, h, D), dtype=x.dtype, device=x.device)
    torch.distributed.all_to_all_single(
        out, inp, output_split_sizes=sizes, input_split_sizes=[s] * cp_size, group=cp_group
    )
    return out.permute(1, 0, 2, 3).contiguous()  # [B, L, h, D]


def ulysses_head_to_seq(x: Tensor, cp_group: ProcessGroup) -> Tensor:
    """ulysses_seq_to_head의 역: [B, L, H/cp, D] → [B, s_local, H, D]."""
    cp_size = cp_group.size()
    B, L, h, D = x.shape
    sizes = cp_split_sizes(L, cp_size)
    s = sizes[cp_group.rank()]
    inp = x.permute(1, 0, 2, 3).contiguous()  # [L, B, h, D]
    out = torch.empty((cp_size * s, B, h, D), dtype=x.dtype, device=x.device)
    torch.distributed.all_to_all_single(
        out, inp, output_split_sizes=[s] * cp_size, input_split_sizes=sizes, group=cp_group
    )
    # [cp, s, B, h, D] -> [B, s, cp, h, D] -> [B, s, H, D]
    return out.reshape(cp_size, s, B, h, D).permute(2, 1, 0, 3, 4).reshape(B, s, cp_size * h, D)
