# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""All-gather that has finished when the next op reads it."""

import math
import os

from tt_strata.kernels._source import path_in_use

_SEMAPHORES = {}


def _on_ring(ttnn, device, tensor):
    """True where TT-NN runs a gather of this tensor as a ring: 1D ring fabric, an even number of chips from
    four, and a link from the last chip back to the first. A mesh graph that declares a line has no such link."""
    count = getattr(device, "get_num_devices", None)
    query = getattr(ttnn, "get_fabric_config", None)
    if not callable(count) or query is None or not hasattr(ttnn, "create_global_semaphore"):
        return False
    chips = count()
    if not isinstance(chips, int) or chips < 4 or chips % 2:
        return False
    if query(device) != ttnn.FabricConfig.FABRIC_1D_RING:
        return False
    shape = list(device.shape)
    ring = ttnn.Topology.Ring
    return chips in shape and ttnn.get_usable_topology(tensor, ring, shape.index(chips)) == ring


def _semaphores(ttnn, device):
    """Two sets a device, used in turn, so that one gather and the next in a program or trace never share one."""
    entry = _SEMAPHORES.get(device.id())
    if entry is None or entry[0] is not device:
        grid = device.compute_with_storage_grid_size()
        cores = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))}
        )

        def make():
            return ttnn.create_global_semaphore(device, cores, 0)

        entry = [device, [([make(), make()], make()) for _ in range(2)], 0]
        _SEMAPHORES[device.id()] = entry
    entry[2] ^= 1
    return entry[1][entry[2]]


def all_gather(tensor, *, dim, memory_config=None, **options):
    """ttnn.all_gather, or ttnn.experimental.all_gather_async on a ring of four chips.

    On such a ring, ttnn.all_gather (TT-NN 0.83) sends its packets by turns over two routes and its
    completion signal over one. The chip opposite the sender can finish the op before the last
    packets arrive, and the next op then reads stale values. all_gather_async signals behind the
    data on the same route. TT-NN 0.84 signals on both routes (tt-metal #67198).
    STRATA_CCL_ASYNC_GATHER=0 goes back to ttnn.all_gather.
    """
    import ttnn

    device = tensor.device() if hasattr(tensor, "device") else None
    if os.environ.get("STRATA_CCL_ASYNC_GATHER", "1") == "0" or not _on_ring(ttnn, device, tensor):
        return ttnn.all_gather(tensor, dim=dim, memory_config=memory_config, **options)
    path_in_use("STRATA_CCL_ASYNC_GATHER")
    done, barrier = _semaphores(ttnn, device)
    # Up to 64 tiles a chip, one worker a link is faster than TT-NN's own choice (16 against 25 us for a row of 2,048).
    tiles = math.prod(tensor.padded_shape) // 1024
    workers = {"num_workers_per_link": 1} if tiles <= 64 else {}
    return ttnn.experimental.all_gather_async(
        tensor,
        dim=dim,
        multi_device_global_semaphore=done,
        barrier_semaphore=barrier,
        num_links=options.get("num_links") or int(os.environ.get("STRATA_CCL_LINKS") or 2),
        memory_config=memory_config,
        topology=ttnn.Topology.Ring,
        **workers,
    )
