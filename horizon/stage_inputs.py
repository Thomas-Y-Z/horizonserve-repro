"""Qwen codec handoff for the pinned vLLM-Omni runtime."""
from vllm.logger import init_logger
from vllm_omni.inputs.data import OmniTokensPrompt

logger = init_logger(__name__)
# Qwen2.5-Omni-7B has 8193 codec entries plus one embedding padding row.
CODEC_EMBEDDING_COUNT = 8194
CODEC_BOS = 8293
CODEC_EOS = 8294


def talker_to_wave(stage_list, engine_input_source, prompt=None, requires_multimodal_data=False):
    requests = []
    for output in stage_list[engine_input_source[0]].engine_outputs:
        original = list(output.outputs[0].token_ids)
        # Keep ordinary codes and let the decoder strip its normal edge markers.
        # A non-code control token in the middle would crash the decoder.
        tokens = original[:1] if original and original[0] == CODEC_BOS else []
        removed = 0
        for index, token in enumerate(original):
            if 0 <= token < CODEC_EMBEDDING_COUNT:
                tokens.append(token)
            elif token == CODEC_EOS and index == len(original) - 1:
                tokens.append(token)
            elif token != CODEC_BOS or index != 0:
                removed += 1
        if not any(0 <= token < CODEC_EMBEDDING_COUNT for token in tokens):
            raise ValueError("Talker produced no decodable audio tokens")
        if removed:
            logger.warning("Removed %d out-of-range talker tokens before audio decoding", removed)
        requests.append(OmniTokensPrompt(prompt_token_ids=tokens))
    return requests
