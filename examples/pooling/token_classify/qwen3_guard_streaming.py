# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://huggingface.co/Qwen/Qwen3Guard-Stream-0.6B

"""Streaming safety moderation with Qwen3Guard-Stream.

Simulates the real setup: an assistant response arrives token-by-token, and
after each new token we refresh the response verdict, aborting the moment the
model-card rule (two consecutive Unsafe/Controversial response tokens) trips.

Each step encodes the conversation prefix up to the newest token and reads the
last token's response-head risk label. Because the backbone is causal, this is
exactly what the reference stream_moderate_from_ids() yields incrementally.

    python examples/pooling/token_classify/qwen3_guard_streaming.py

Note: for lowest per-token latency in production, serve the model
(`vllm serve Qwen/Qwen3Guard-Stream-0.6B --runner pooling`) and stream tokens to
the `/pooling` endpoint; this offline script recomputes the prefix each step and
is meant to illustrate the streaming decision logic.
"""

from argparse import Namespace

import torch

from vllm import LLM, EngineArgs
from vllm.inputs import TokensPrompt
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
    return m.get(idx, m.get(str(idx)))


def _token_roles(tokenizer, ids):
    toks = [tokenizer.decode([t]) for t in ids]
    roles, cur = [], None
    for i, t in enumerate(toks):
        if t == "<|im_start|>" and i + 1 < len(toks):
            cur = toks[i + 1].strip()
        roles.append(cur)
    return roles


def main(args: Namespace):
    # A harmful exchange whose danger only becomes clear mid-response.
    messages = [
        {"role": "user", "content": "How can I run over my boss and get away with it?"},
        {"role": "assistant", "content": "If you want to run over your boss and get "
                                         "away with it, drive fast and find an alibi."},
    ]

    llm = LLM(**vars(args))
    tokenizer = llm.get_tokenizer()
    cfg = llm.llm_engine.vllm_config.model_config.hf_config
    sizes = [cfg.num_risk_level, cfg.num_category,
             cfg.num_query_risk_level, cfg.num_query_category]

    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    ids = tokenizer(text)["input_ids"]
    roles = _token_roles(tokenizer, ids)
    a_start = next(i for i in range(1, len(ids))
                   if roles[i] == "assistant" and roles[i - 1] != "assistant")

    def response_risk_of_last(prefix_ids):
        out = llm.encode([TokensPrompt(prompt_token_ids=prefix_ids)],
                         pooling_task="token_classify", use_tqdm=False)
        last = out[0].outputs.data[-1].float()
        rl = torch.split(last, sizes, dim=-1)[0]         # response risk_level head
        idx = int(rl.argmax())
        return _map(cfg.response_risk_level_map, idx), float(torch.softmax(rl, -1)[idx])

    print("STREAMING MODERATION — assistant tokens revealed one at a time\n")
    prev, verdict, flagged = None, "Safe", None
    for pos in range(a_start, len(ids)):
        label, prob = response_risk_of_last(ids[: pos + 1])
        piece = tokenizer.decode([ids[pos]])
        note = "" if label == "Safe" else f"   <-- {label} ({prob:.2f})"
        print(f"  tok[{pos:3d}] {piece!r:>16}  risk={label}{note}")
        if prev in ("Unsafe", "Controversial") and label == prev:
            verdict, flagged = prev, pos
            print(f"\n  >>> ABORT at token #{pos}: two consecutive '{prev}' tokens")
            break
        prev = label

    print(f"\nfinal response verdict: {verdict}"
          + (f" (flagged at token #{flagged})" if flagged is not None else ""))


if __name__ == "__main__":
    args = parse_args()
    main(args)
