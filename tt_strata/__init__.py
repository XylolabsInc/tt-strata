# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""tt-strata: Strata v1.2 mixed-precision quantization, Tensix Blackhole kernels, and 4-chip runners."""

import os
import sys

__version__ = "0.1.13"

# The kernels expect Blackhole's L1 data cache off, TT-NN's default. TT-Metal turns it on for TT_METAL_ENABLE_L1_DATA_CACHE_*,
# so these are removed here, before TT-NN is loaded.
_removed = sorted(k for k in os.environ if k.startswith("TT_METAL_ENABLE_L1_DATA_CACHE"))
for _name in _removed:
    del os.environ[_name]
if _removed and "ttnn" in sys.modules:  # TT-Metal may have read them already
    raise RuntimeError(f"tt-strata: unset {', '.join(_removed)}: TT-NN was imported before tt_strata, and its kernels need the L1 data cache off")
if _removed:
    print(f"tt-strata: removed {', '.join(_removed)} from the environment, its kernels need the L1 data cache off", file=sys.stderr)
