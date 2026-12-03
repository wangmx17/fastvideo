"""Expose MUSA FA post3's native dense forward to dispatcher-based SAC.

The existing FA/FastVideo autograd.Function still owns backward. Importing this
module installs the bridge in this process; installed FA files are not modified.
This adapter targets eager execution with flash-attn 2.8.3.post3.
"""

import torch
import flash_attn
from flash_attn.backends import musa as backend


_LIBRARY = None
_FORWARD_OP = None


def install_flash_attn_bridge():
    global _LIBRARY, _FORWARD_OP
    if _FORWARD_OP is not None:
        return _FORWARD_OP
    if flash_attn.__version__ != "2.8.3.post3":
        raise RuntimeError("This MUSA FA bridge requires flash-attn 2.8.3.post3")

    original_resolver = backend._resolve_extension_op
    native_forward = original_resolver("dense_fwd")
    library = torch.library.Library("fastvideo_fa", "DEF")
    library.define(
        "dense_fwd(Tensor q, Tensor k, Tensor v, Tensor? out, Tensor? alibi, "
        "float dropout, float scale, bool causal, int left, int right, "
        "float softcap, bool return_softmax, Tensor? mask) -> (Tensor, Tensor, Tensor)"
    )

    def dense_forward(q, k, v, out, alibi, dropout, scale, causal,
                      left, right, softcap, return_softmax, mask):
        # SAC caches returned tensors: an in-place output buffer is unsupported.
        if out is not None:
            raise ValueError("The FA SAC bridge requires out=None")
        return native_forward(q, k, v, out, alibi, dropout, scale, causal,
                              left, right, softcap, return_softmax, mask)

    library.impl("dense_fwd", dense_forward, "CompositeExplicitAutograd")
    op = torch.ops.fastvideo_fa.dense_fwd.default

    def resolve_extension_op(*names):
        if names == ("dense_fwd",):
            return op
        return original_resolver(*names)

    # Keep the Library alive for as long as the resolver can return this op.
    _LIBRARY = library
    _FORWARD_OP = op
    backend._resolve_extension_op = resolve_extension_op
    return op


FA_DENSE_FORWARD_OP = install_flash_attn_bridge()
