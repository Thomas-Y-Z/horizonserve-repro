"""Shim: expose vLLM's bundled flash-attention kernels under the `flash_attn_interface`
name that vllm_omni.diffusion.attention.backends.utils.fa probes for (BAGEL DiT needs
flash_attn_varlen_func; the flash-attn package itself is not installed in this env)."""
import torch
from vllm.vllm_flash_attn import flash_attn_varlen_func as _varlen

_FA_VERSION = [3]


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0,
                           softmax_scale=None, causal=False, **_):
    kw = dict(q=q, k=k, v=v, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k, max_seqlen_q=int(max_seqlen_q),
              max_seqlen_k=int(max_seqlen_k), softmax_scale=softmax_scale, causal=causal)
    while True:
        try:
            return _varlen(**kw, fa_version=_FA_VERSION[0])
        except Exception:
            if _FA_VERSION[0] == 2:
                raise
            _FA_VERSION[0] = 2


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **_):
    b, s, h, d = q.shape
    sk = k.shape[1]
    cq = torch.arange(0, (b + 1) * s, s, dtype=torch.int32, device=q.device)
    ck = torch.arange(0, (b + 1) * sk, sk, dtype=torch.int32, device=q.device)
    out = flash_attn_varlen_func(q.reshape(b * s, h, d), k.reshape(b * sk, *k.shape[2:]),
                                 v.reshape(b * sk, *v.shape[2:]), cq, ck, s, sk, softmax_scale=softmax_scale,
                                 causal=causal)
    return out.reshape(b, s, h, -1)
