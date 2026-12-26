# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import os

import pytest
import torch

from tt_strata.runners.prompt_pieces import one_row


pytestmark = pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR") and os.getenv("TENSIX_RUN_SILICON") != "1",
    reason="requires a chip or the simulator",
)


def slice_row(x, row, layout):
    import ttnn

    rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    ttnn.deallocate(x)
    selected = ttnn.slice(rm, [0, 0, row, 0], [1, 1, row + 1, int(rm.shape[-1])])
    ttnn.deallocate(rm)
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        return selected
    out = ttnn.to_layout(selected, layout)
    ttnn.deallocate(selected)
    return out


@pytest.mark.parametrize("rows, offsets", [(32, (30, 1, 0, 1, 31)), (512, (510, 33, 32, 31, 0, 1, 511, 33))])
@pytest.mark.parametrize("row_major", [False, True])
def test_one_row_cache_and_bits(rows, offsets, row_major):
    import ttnn

    device = ttnn.open_device(device_id=0)
    layout = ttnn.ROW_MAJOR_LAYOUT if row_major else ttnn.TILE_LAYOUT
    piece = torch.randn(1, 1, rows, 128, generator=torch.Generator().manual_seed(12)).to(torch.bfloat16)
    piece[0, 0, :, 0] = -0.0

    def run(select):
        device.disable_and_clear_program_cache()
        device.enable_program_cache()
        outputs, counts = [], []
        for row in offsets:
            x = ttnn.from_torch(piece, layout=ttnn.TILE_LAYOUT, device=device)
            out = select(x, row, layout=layout)
            assert out.layout == layout
            result = ttnn.to_torch(out)
            assert result.shape == (1, 1, 1, 128)
            outputs.append(result.view(torch.int16))
            ttnn.deallocate(out)
            counts.append(device.num_program_cache_entries())
        return torch.cat(outputs, dim=2), counts

    try:
        before, old_counts = run(slice_row)
        after, new_counts = run(one_row)
        print(f"{rows}x128 {layout} rows {offsets}: slice {old_counts}, embedding {new_counts}")
        assert torch.equal(after, before)
        assert torch.equal(after.view(torch.bfloat16), piece[:, :, list(offsets), :])
        assert new_counts == [new_counts[0]] * len(offsets)
    finally:
        ttnn.close_device(device)
