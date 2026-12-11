# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch-config selection for the ReplaySSM decode kernels (Mamba2
output_only and GDN).
"""

import functools

from vllm.platforms import current_platform
from vllm.triton_utils import triton


@functools.cache
def _is_blackwell() -> bool:
    try:
        return current_platform.is_device_capability_family(100)
    except Exception:
        return False


def _dstate_tile(dstate: int, tile: int) -> int:
    return max(16, min(tile, triton.next_power_of_2(dstate)))


def _mamba2_output_only(dstate, L, is_blackwell):
    if is_blackwell:
        return 64, 1, _dstate_tile(dstate, 32), _dstate_tile(dstate, 64), 2
    return 16, 1, _dstate_tile(dstate, 64), _dstate_tile(dstate, 128), 2


GDN_MAX_BUFFER_LEN = 32

GDN_DECODE_TIERS = {
    (True, True): (
        (64, (16, 4, 1, 1)),
        (192, (32, 2, 1, 2)),
        (2048, (64, 2, 1, 4)),
        (None, (64, 1, 1, 8)),
    ),
    (True, False): (
        (128, (32, 4, 2, 1)),
        (256, (32, 2, 3, 1)),
        (4096, (64, 1, 2, 4)),
        (None, (128, 1, 2, 8)),
    ),
    (False, True): (
        (48, (16, 4, 2, 1)),
        (192, (32, 2, 1, 2)),
        (None, (64, 2, 1, 4)),
    ),
    (False, False): (
        (192, (16, 1, 1, 1)),
        (1024, (32, 1, 2, 2)),
        (None, (64, 1, 3, 4)),
    ),
}


def _gdn_decode(is_blackwell, fp32_rings, num_state_heads):
    for max_heads, cfg in GDN_DECODE_TIERS[(is_blackwell, fp32_rings)]:
        if max_heads is None or num_state_heads <= max_heads:
            return cfg
    raise AssertionError("the last GDN decode tier is unbounded")


GDN_VERIFY_FP32_MAX_TOKENS = 4
GDN_VERIFY_FP32_TIERS = {
    True: ((1023, None), (None, (128, 8, 8, 3))),
    False: ((511, None), (1023, (64, 8, 8, 3)), (None, (128, 8, 8, 3))),
}
GDN_VERIFY_TILE_TIERS = {
    True: ((64, 32), (None, 64)),
    False: ((64, 32), (128, 64), (None, None)),
}


def _tier(tiers, num_state_heads):
    for max_heads, cfg in tiers:
        if max_heads is None or num_state_heads <= max_heads:
            return cfg
    raise AssertionError("the last tier is unbounded")


def _gdn_verify(
    is_blackwell, num_state_heads, head_k_dim, head_v_dim, query_len, state_fp32
):
    if state_fp32 and query_len <= GDN_VERIFY_FP32_MAX_TOKENS and head_k_dim >= 16:
        cfg = _tier(GDN_VERIFY_FP32_TIERS[is_blackwell], num_state_heads)
        if cfg is not None:
            block_v, block_k, block_k_fold, num_stages = cfg
            return ("fp32", min(block_v, head_v_dim), block_k, block_k_fold, num_stages)
    tiers = GDN_VERIFY_TILE_TIERS[state_fp32]
    return ("tile", min(_tier(tiers, num_state_heads) or head_v_dim, head_v_dim))


def get_replayssm_config(kernel: str, **shape) -> tuple:
    bw = _is_blackwell()
    if kernel == "mamba2_output_only":
        return _mamba2_output_only(shape["dstate"], shape.get("L", 16), bw)
    if kernel == "gdn_decode":
        return _gdn_decode(
            bw, shape.get("fp32_rings", False), shape.get("num_state_heads", 0)
        )
    if kernel == "gdn_verify":
        return _gdn_verify(
            bw,
            shape["num_state_heads"],
            shape["head_k_dim"],
            shape["head_v_dim"],
            shape["query_len"],
            shape["state_fp32"],
        )
    raise ValueError(f"unknown ReplaySSM kernel config key: {kernel}")
