# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Build the optional ctypes helper into a Linux x86-64 wheel."""

import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        self._native_dir = None
        if version != "standard" or sys.platform != "linux" or platform.machine() != "x86_64":
            return
        compiler = shlex.split(os.environ.get("CC", "cc"))
        if not compiler or shutil.which(compiler[0]) is None:
            return
        source = Path(self.root) / "tt_strata/kernels/cpp/v2/trit_gu.cpp"
        self._native_dir = TemporaryDirectory(prefix="strata-wheel-")
        library = Path(self._native_dir.name) / "libstrata_trit.so"
        try:
            subprocess.run(
                [*compiler, "-O3", "-std=c11", "-shared", "-fPIC",
                 "-DSTRATA_TRIT_HOST", "-x", "c", str(source), "-o", str(library)],
                check=True, timeout=120,
            )
        except BaseException:
            self._native_dir.cleanup()
            raise
        build_data["force_include"][str(library)] = "tt_strata/kernels/v2/libstrata_trit.so"
        build_data["pure_python"] = False
        build_data["tag"] = "py3-none-linux_x86_64"

    def finalize(self, version, build_data, artifact_path):
        if self._native_dir is not None:
            self._native_dir.cleanup()
