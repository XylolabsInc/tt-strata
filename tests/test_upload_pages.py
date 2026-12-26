# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Expert uploads never use a page on which TT-Metal 0.83.0 loses the end of its command queue."""

import numpy as np
import pytest

from tt_strata.kernels.strata_moe_tp4i import small_page_sharded_layout

LIMIT, FETCH, PIECE, HEAD = 130880, 131072, 4096, 48


def parts(page, left):
    """Do host and chip part when `left` bytes remain in the queue and one row of `page` bytes is written?
    Host: write_sharded_buffer_to_core in impl/buffers/dispatch.cpp. Chip: read_from_pcie in cq_prefetch.cpp."""
    pieces = -(-page // PIECE) if page > LIMIT else 1
    done = 0
    while done < pieces:
        size = PIECE if pieces > 1 else page
        fits = (min(left, FETCH) - HEAD) // size
        host_jumps = fits <= 0
        if host_jumps:
            fits = (FETCH - HEAD) // size
        rest = pieces - done
        take = 1 if rest == 1 else min(rest - 1, fits)
        data = page - done * PIECE if rest == 1 else take * PIECE
        command = (HEAD + data + 63) // 64 * 64
        if host_jumps != (command > left):
            return True
        if host_jumps:
            return False
        left -= command
        done += take
    return False


def ends_that_part(page):
    return sum(parts(page, left) for left in range(64, page + 8192, 64))


def test_the_queue_model_finds_the_known_case():
    assert ends_that_part(246976) == 45  # 1,280 to 4,096 bytes left
    assert ends_that_part(61 * PIECE) == 0  # no short last piece
    assert ends_that_part(127680) == ends_that_part(16384) == 0  # one piece


@pytest.mark.parametrize("width", [246976, 249664, 181248, 235520, 136128, 127680, 33088, 32768, 10880, 64])
def test_every_expert_page_stays_with_the_queue(width):
    arr = np.zeros((1, 16, 4 * width), dtype=np.uint8)
    _, _, page = small_page_sharded_layout(arr, 16, width, 4)
    assert page <= 32768 and ends_that_part(page) == 0
