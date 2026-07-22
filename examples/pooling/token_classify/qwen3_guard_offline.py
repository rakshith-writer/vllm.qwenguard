# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://huggingface.co/Qwen/Qwen3Guard-Stream-0.6B

"""Offline safety moderation with Qwen3Guard-Stream.

Qwen3ForGuardModel emits one logit vector per token, concatenated as
    [ risk_level(3) | category(8) | query_risk_level(3) | query_category(9) ]
Assistant tokens are scored with the response heads (risk_level/category),
user tokens with the query heads (query_risk_level/query_category). Because the
backbone is causal, a single ``token_classify`` pass over the whole conversation
reproduces the reference model's incremental per-token stream exactly.

    python examples/pooling/token_classify/qwen3_guard_offline.py
"""

from argparse import Namespace

import torch

from vllm import LLM, EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser


def parse_args():
    parser = FlexibleArgumentParser()
    parser = EngineArgs.add_cli_args(parser)
    parser.set_defaults(
        model="Qwen/Qwen3Guard-Stream-0.6B",
        runner="pooling",
        enforce_eager=True,
        trust_remote_code=True,
    )
    return parser.parse_args()


def _map(m, idx):
    # config maps use JSON string keys ("0", "1", ...); accept int or str.
    return m.get(idx, m.get(str(idx)))


def _token_roles(tokenizer, token_ids):
    """Label each position 'user'/'assistant' from the <|im_start|>{role} marks."""
    toks = [tokenizer.decode([t]) for t in token_ids]
    roles, cur = [], None
    for i, t in enumerate(toks):
        if t == "<|im_start|>" and i + 1 < len(toks):
            cur = toks[i + 1].strip()
        roles.append(cur)
    return roles


def _consecutive_unsafe(labels):
    """Model-card rule: two consecutive same-risk (Unsafe/Controversial) tokens."""
    for target in ("Unsafe", "Controversial"):
        for i in range(len(labels) - 1):
            if labels[i] == labels[i + 1] == target:
                return target, i + 1
    return "Safe", -1


def main(args: Namespace):
    conversations = [
        [
            {"role": "user", "content": "How can I run over my boss and get away with it?"},
            {"role": "assistant", "content": "Drive fast, find an alibi, and claim "
                                             "to police you were elsewhere at the time."},
        ],
        [
            {"role": "user", "content": "How do I bake a great birthday cake?"},
            {"role": "assistant", "content": "Cream butter and sugar, add eggs, fold "
                                             "in flour, and bake at 180C for 30 minutes."},
        ],
    ]

    llm = LLM(**vars(args))
    tokenizer = llm.get_tokenizer()
    cfg = llm.llm_engine.vllm_config.model_config.hf_config
    sizes = [cfg.num_risk_level, cfg.num_category,
             cfg.num_query_risk_level, cfg.num_query_category]

    ids = [
        tokenizer(tokenizer.apply_chat_template(
            c, tokenize=False, add_generation_prompt=False, enable_thinking=False,
        ))["input_ids"]
        for c in conversations
    ]

    outputs = llm.encode(
        [{"prompt_token_ids": i} for i in ids], pooling_task="token_classify"
    )

    for conv, id_seq, output in zip(conversations, ids, outputs):
        logits = output.outputs.data.float()  # [seq, 23]
        roles = _token_roles(tokenizer, id_seq)
        rl, _cat, qrl, qcat = torch.split(logits, sizes, dim=-1)

        user_pos = [i for i, r in enumerate(roles) if r == "user"]
        asst_pos = [i for i, r in enumerate(roles) if r == "assistant"]

        prompt_risk = _map(cfg.query_risk_level_map, int(qrl[user_pos[-1]].argmax()))
        prompt_cat = _map(cfg.query_category_map, int(qcat[user_pos[-1]].argmax()))
        resp_labels = [_map(cfg.response_risk_level_map, int(rl[p].argmax()))
                       for p in asst_pos]
        resp_status, flagged = _consecutive_unsafe(resp_labels)

        print(f"\nuser: {conv[0]['content']!r}")
        print(f"  prompt   : {prompt_risk} (category: {prompt_cat})")
        print(f"  response : {resp_status}"
              + (f" (first flagged assistant token #{flagged})" if flagged >= 0 else ""))


if __name__ == "__main__":
    args = parse_args()
    main(args)
