# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""GGUF-style text encoder loading."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_encoder_maps_gguf_weight_types_to_fused_shards():
    from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder

    def mapped(name):
        return MiniMaxH3Qwen3VLEncoder._map_weight_name(None, name)

    assert mapped("model.language_model.layers.0.self_attn.v_proj.weight_type") == (
        "text_model.layers.0.self_attn.qkv_proj.weight_type",
        "v",
    )
    assert mapped("model.language_model.layers.0.mlp.up_proj.weight_type") == (
        "text_model.layers.0.mlp.gate_up_proj.weight_type",
        1,
    )
    assert mapped("model.language_model.layers.0.mlp.down_proj.weight_type") == (
        "text_model.layers.0.mlp.down_proj.weight_type",
        None,
    )


class _ParamCalls:
    def __init__(self):
        self.calls = []

    def load_qkv_weight(self, **kwargs):
        self.calls.append(("qkv", kwargs))

    def load_merged_column_weight(self, **kwargs):
        self.calls.append(("merged", kwargs))

    def load_row_parallel_weight(self, **kwargs):
        self.calls.append(("row", kwargs))


def test_encoder_vllm_parameter_loaders_take_this_ranks_rows():
    from vllm_omni.diffusion.models.minimax_h3 import encoder

    qkv = SimpleNamespace(local_num_heads=2, local_num_kv_heads=1, head_dim=2, _tp_rank=1)
    param = _ParamCalls()
    k_rows = torch.arange(8).view(4, 2)  # two ranks of kv_local=2 rows
    encoder.MiniMaxH3Qwen3VLQKVParallelLinear.weight_loader_v2(qkv, param, k_rows, "k")
    encoder.MiniMaxH3Qwen3VLQKVParallelLinear.weight_loader_v2(qkv, param, torch.tensor(12), "k")
    (_, k_call), (_, type_call) = param.calls
    assert torch.equal(k_call["loaded_weight"], k_rows[2:4])
    assert (k_call["shard_offset"], k_call["shard_size"], k_call["tp_rank"]) == (4, 2, 0)
    assert type_call["loaded_weight"].ndim == 0

    merged = SimpleNamespace(intermediate_size_per_partition=3, _tp_rank=0)
    param = _ParamCalls()
    encoder.MiniMaxH3Qwen3VLMergedColumnParallelLinear.weight_loader_v2(merged, param, torch.ones(6, 2), 1)
    (_, up_call) = param.calls[0]
    assert (up_call["shard_id"], up_call["shard_offset"], up_call["shard_size"]) == (1, 3, 3)
    assert up_call["loaded_weight"].shape == (3, 2)

    row = SimpleNamespace(_tp_size=2, quant_method=object())
    with pytest.raises(NotImplementedError, match="text_encoder_tp_size=1"):
        encoder.MiniMaxH3Qwen3VLRowParallelLinear.weight_loader_v2(row, _ParamCalls(), torch.ones(2, 2))
