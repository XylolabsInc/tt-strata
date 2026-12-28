# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""All-gather that has finished when the next op reads it."""

import os

from tt_strata.kernels._source import path_in_use

_SEMAPHORES = {}


def _on_ring(ttnn, device):
    """True on a mesh of four or more chips (an even number) that runs a 1D ring fabric."""
    count = getattr(device, "get_num_devices", None)
    query = getattr(ttnn, "get_fabric_config", None)
    if not callable(count) or query is None or not hasattr(ttnn, "create_global_semaphore"):
        return False
    chips = count()
    if not isinstance(chips, int) or chips < 4 or chips % 2:
        return False
    return query(device) == ttnn.FabricConfig.FABRIC_1D_RING


def _semaphores(ttnn, device):
    """Two sets a device, used in turn, so that consecutive gathers never share one."""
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
    if os.environ.get("STRATA_CCL_ASYNC_GATHER", "1") == "0" or not _on_ring(ttnn, device):
        return ttnn.all_gather(tensor, dim=dim, memory_config=memory_config, **options)
    path_in_use("STRATA_CCL_ASYNC_GATHER")
    done, barrier = _semaphores(ttnn, device)
    return ttnn.experimental.all_gather_async(
        tensor,
        dim=dim,
        multi_device_global_semaphore=done,
        barrier_semaphore=barrier,
        num_links=options.get("num_links") or 2,
        memory_config=memory_config,
        topology=ttnn.Topology.Ring,
    )
