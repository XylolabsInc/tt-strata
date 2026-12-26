# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import sys
from unittest.mock import MagicMock, call

from tt_strata.runners.prompt_pieces import one_row


def test_one_row_uses_a_replicated_runtime_index(monkeypatch):
    tt = MagicMock()
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    x = MagicMock()
    x.shape = (1, 1, 32, 128)
    rm = tt.to_layout.return_value
    rm.shape = x.shape
    dev = rm.device.return_value
    dev.get_num_devices.return_value = 4
    index = tt.from_torch.return_value

    for row in (30, 1):
        tt.reset_mock()
        out = one_row(x, row)
        tt.slice.assert_not_called()
        tt.to_layout.assert_called_once_with(x, tt.ROW_MAJOR_LAYOUT)
        tt.ReplicateTensorToMesh.assert_called_once_with(dev)
        args, kwargs = tt.from_torch.call_args
        assert args[0].tolist() == [row]
        assert kwargs == dict(dtype=tt.uint32, layout=tt.ROW_MAJOR_LAYOUT, device=dev,
                              mesh_mapper=tt.ReplicateTensorToMesh.return_value)
        tt.embedding.assert_called_once_with(index, rm, layout=tt.TILE_LAYOUT)
        assert tt.deallocate.call_args_list == [call(x), call(index), call(rm)]
        assert out is tt.unsqueeze_to_4D.return_value
