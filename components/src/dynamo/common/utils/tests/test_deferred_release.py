# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the deferred release of prompt objects at stream end."""

import asyncio
import gc
import weakref

import pytest

from dynamo.common.utils.deferred_release import (
    DEFER_PROMPT_FREE_ENV,
    DeferredRelease,
    defer_prompt_free_seconds,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


class _Prompt(list):
    """A list that can be weakly referenced, standing in for the token ids."""


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, 0.0),
        ("", 0.0),
        ("0", 0.0),
        ("-1", 0.0),
        ("inf", 0.0),
        ("x", 0.0),
        ("0.02", 0.02),
        ("1", 1.0),
    ],
)
def test_delay_parsing(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(DEFER_PROMPT_FREE_ENV, raising=False)
    else:
        monkeypatch.setenv(DEFER_PROMPT_FREE_ENV, value)
    assert defer_prompt_free_seconds() == expected
    assert (DeferredRelease.from_env() is None) == (expected == 0.0)


def test_release_without_a_loop_is_immediate():
    prompt = _Prompt(range(8))
    ref = weakref.ref(prompt)
    release = DeferredRelease(0.5)
    release.hold(prompt, None)
    assert len(release) == 1
    del prompt
    release.release_later()
    gc.collect()
    assert ref() is None


@pytest.mark.asyncio
async def test_objects_outlive_the_stream_and_are_freed_after_the_delay():
    prompt = _Prompt(range(1000))
    ref = weakref.ref(prompt)
    release = DeferredRelease(0.05)
    release.hold(prompt)
    del prompt
    release.release_later()
    assert len(release) == 0
    # Still alive on the stream-end path ...
    gc.collect()
    assert ref() is not None
    # ... and gone once the delay has passed.
    await asyncio.sleep(0.15)
    gc.collect()
    assert ref() is None
