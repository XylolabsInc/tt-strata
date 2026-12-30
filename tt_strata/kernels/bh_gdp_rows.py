# SPDX-License-Identifier: Apache-2.0
"""TP4 Nemo decode only. Scatter FP32 tile rows to the recurrence operands."""
from ._source import load_cpp, path_in_use

SWITCH = "STRATA_NEMO_GDP_ROWS"
WIDTHS = (128,) * 4 + (64,) * 3 + (1,) * 4


def plan():
    """(input, page, scalar column or 32 for full row, output, page)."""
    for h in range(10):
        for tile in range(4):
            yield 0, h*4 + tile, 32, 0, h*4 + tile
        yield 2, 0, h, 7, h
        for u in range(3):
            i = h*3 + u
            for tile in range(4):
                yield 0, (10+i)*4 + tile, 32, 1+u, h*4 + tile
            for tile in range(2):
                yield 1, i*2 + tile, 32, 4+u, h*2 + tile
            yield 3, 0, i, 8+u, h


# Keep row and scalar tasks on separate workers. They overwrite the same
# positions on each pass, so a worker only needs to clear the padding once.
def batches():
    for scalar, workers in ((False, 80), (True, 20)):
        tasks = [t for t in plan() if (t[2] < 32) == scalar]
        for i in range(workers):
            yield tasks[i::workers]


_BATCHES = tuple(batches())


def split(qk, v, decay, beta):
    import ttnn
    inputs = (qk, v, decay, beta)
    shapes = ((1, 40, 1, 128), (10, 3, 1, 64), (1, 1, 1, 32), (1, 1, 1, 32))
    for x, shape in zip(inputs, shapes, strict=True):
        if (x.is_sharded() or x.layout != ttnn.TILE_LAYOUT or x.dtype != ttnn.float32
                or tuple(x.shape) != shape):
            raise ValueError(f"unsupported GDP input {x.shape}, {x.dtype}, {x.layout}")
    outputs = [ttnn.allocate_tensor_on_device(ttnn.Shape([1, 10, 1, w]), ttnn.float32,
               ttnn.TILE_LAYOUT, qk.device(), ttnn.DRAM_MEMORY_CONFIG) for w in WIDTHS]
    cr = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 9))])
    rt = ttnn.RuntimeArgs()
    addrs = [int(t.buffer_address()) for t in inputs]
    dests = [int(t.buffer_address()) for t in outputs]
    for i, batch in enumerate(_BATCHES):
        args = [*addrs, len(batch)]
        for src, page, column, dst, out_page in batch:
            args.extend((src, page, column, dests[dst], out_page))
        rt[i % 10][i // 10] = args
    ct = []
    for t in (*inputs, outputs[0]):
        ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    kernel = ttnn.KernelDescriptor(
        kernel_source=load_cpp("bh_gdp_rows.cpp"), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=cr, compile_time_args=ct, runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
    scratch = ttnn.CBDescriptor(total_size=8192, core_ranges=cr, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=4096)])
    ttnn.generic_op([*inputs, *outputs], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[scratch]))
    path_in_use(SWITCH)
    return outputs[0], outputs[1:4], outputs[4:7], outputs[7], outputs[8:]
