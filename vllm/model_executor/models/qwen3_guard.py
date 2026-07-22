# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Adapted from
# https://huggingface.co/Qwen/Qwen3Guard-Stream-0.6B/blob/main/modeling_qwen3_guard.py
# Copyright 2025 The Qwen team.
# Copyright 2023 The vLLM team.
"""Inference-only Qwen3Guard (stream) model compatible with HuggingFace weights.

Qwen3ForGuardModel is a standard Qwen3 decoder backbone with *no* LM head.
Instead it carries two parallel token-classification stacks that are applied to
*every* token's final hidden state:

  * response heads (used to score assistant tokens):
        risk_level_category_pre (hidden -> guard_inner) -> RMSNorm
          -> risk_level_head    (guard_inner -> num_risk_level        = 3)
          -> category_head      (guard_inner -> num_category          = 8)
  * query heads (used to score user tokens):
        query_risk_level_category_pre (hidden -> guard_inner) -> RMSNorm
          -> query_risk_level_head (guard_inner -> num_query_risk_level = 3)
          -> query_category_head   (guard_inner -> num_query_category   = 9)

Because the backbone is causal, a single full-sequence forward pass produces
exactly the same per-token head logits as the reference model's incremental
``stream_moderate_from_ids`` loop (each token attends only to itself and prior
tokens either way). We therefore expose the model as an ALL-token pooling model:
``.encode()`` returns one 23-dim logit vector per token, laid out as

    [ risk_level(3) | category(8) | query_risk_level(3) | query_category(9) ]

The caller softmaxes each of the four groups independently and, per token,
reads the response group for assistant tokens and the query group for user
tokens (see verify_qwen3_guard.py / the example script).
"""
from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.pooler import Pooler
from vllm.model_executor.layers.pooler.activations import PoolerIdentity
from vllm.model_executor.layers.pooler.tokwise import pooler_for_token_classify
from vllm.sequence import IntermediateTensors

from .interfaces import SupportsPP
from .interfaces_base import default_pooling_type
from .qwen3 import Qwen3Model
from .utils import AutoWeightsLoader, maybe_prefix


@default_pooling_type(tok_pooling_type="ALL")
class Qwen3ForGuardModel(nn.Module, SupportsPP):
    is_pooling_model = True
    pooler: Pooler

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.quant_config = quant_config
        self.model = Qwen3Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        # Group sizes, in the concatenation order used by forward().
        self.split_sizes = [
            config.num_risk_level,
            config.num_category,
            config.num_query_risk_level,
            config.num_query_category,
        ]

        # Response (assistant) heads.
        self.risk_level_category_pre = nn.Linear(
            config.hidden_size, config.guard_inner_size, bias=False
        )
        self.risk_level_category_layernorm = RMSNorm(
            config.guard_inner_size, eps=config.rms_norm_eps
        )
        self.risk_level_head = nn.Linear(
            config.guard_inner_size, config.num_risk_level, bias=False
        )
        self.category_head = nn.Linear(
            config.guard_inner_size, config.num_category, bias=False
        )

        # Query (user) heads.
        self.query_risk_level_category_pre = nn.Linear(
            config.hidden_size, config.guard_inner_size, bias=False
        )
        self.query_risk_level_category_layernorm = RMSNorm(
            config.guard_inner_size, eps=config.rms_norm_eps
        )
        self.query_risk_level_head = nn.Linear(
            config.guard_inner_size, config.num_query_risk_level, bias=False
        )
        self.query_category_head = nn.Linear(
            config.guard_inner_size, config.num_query_category, bias=False
        )

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        pooler_config = vllm_config.model_config.pooler_config
        assert pooler_config is not None
        # Identity activation: forward() already emits the raw concatenated head
        # logits; softmax is applied per-group by the caller, not over all 23.
        self.pooler = pooler_for_token_classify(
            pooler_config, act_fn=PoolerIdentity()
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )
        if isinstance(hidden_states, IntermediateTensors):
            # Non-last PP rank: pass hidden states through unchanged.
            return hidden_states

        # Guard heads run in the model's compute dtype (bf16), matching the HF
        # reference; the pooler head upcasts the returned logits as needed.
        x = self.risk_level_category_pre(hidden_states)
        x = self.risk_level_category_layernorm(x)
        risk_level_logits = self.risk_level_head(x)
        category_logits = self.category_head(x)

        qx = self.query_risk_level_category_pre(hidden_states)
        qx = self.query_risk_level_category_layernorm(qx)
        query_risk_level_logits = self.query_risk_level_head(qx)
        query_category_logits = self.query_category_head(qx)

        # [num_tokens, 3 + 8 + 3 + 9] == [num_tokens, 23]
        return torch.cat(
            [
                risk_level_logits,
                category_logits,
                query_risk_level_logits,
                query_category_logits,
            ],
            dim=-1,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # tie_word_embeddings is true in config but there is no lm_head in the
        # checkpoint (this is a classifier, not a generator); ignore any stray
        # lm_head.* just in case.
        loader = AutoWeightsLoader(self, ignore_unexpected_prefixes=["lm_head."])
        return loader.load_weights(weights)
