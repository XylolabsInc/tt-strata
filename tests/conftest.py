# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import pytest


def pytest_addoption(parser):
    parser.addoption("--require-chat-references", action="store_true", help="fail on skipped chat reference checks")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item):
    report = yield
    if report.skipped and item.get_closest_marker("chat_reference") and item.config.getoption("--require-chat-references"):
        report.outcome = "failed"
    return report
