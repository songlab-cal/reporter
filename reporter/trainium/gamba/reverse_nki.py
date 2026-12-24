"""Bit-preserving reversal of the free dimension for float32 scan histories."""
import nki
import nki.language as nl
import nki.isa as nisa


@nki.jit
def reverse_rows(value):
    rows, length = value.shape
    assert rows % 128 == 0
    assert length == 2048
    result = nl.ndarray(value.shape, dtype=value.dtype, buffer=nl.shared_hbm)
    for block in nl.affine_range(rows // 128):
        tile = nl.ndarray((128, length), dtype=value.dtype, buffer=nl.sbuf)
        reversed_tile = nl.ndarray((128, length), dtype=value.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=tile, src=value[block * 128:(block + 1) * 128, :])
        nisa.tensor_copy(dst=reversed_tile,
                         src=tile.ap(pattern=[[length, 128], [-1, length]], offset=length - 1))
        nisa.dma_copy(dst=result[block * 128:(block + 1) * 128, :], src=reversed_tile)
    return result
