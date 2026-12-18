"""Direct packed projections share format dispatch and rotation with graph replay."""

from . import triton_kernels as kernels
from .triton_kernels import MixedBank, _offsets

__all__ = ["MixedBank", "_offsets", "dense", "routed"]


def dense(x, p, table, head=False):
    return kernels.dense(x, p, table, head=head)


def routed(x, codes, scales, table, rate, ids, repeat):
    z = x if rate == "mxfp4" else kernels.rotate(x)
    bm = kernels._shape(ids.numel() // ids.size(-1))
    return kernels._launch(
        z,
        codes,
        scales,
        table,
        rate,
        codes.size(-2),
        bm,
        ids=ids,
        repeat=repeat,
        groups=kernels._groups(ids, len(codes), bm),
    )
