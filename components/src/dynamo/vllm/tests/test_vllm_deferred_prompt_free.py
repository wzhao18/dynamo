# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DYN_DEFER_PROMPT_FREE_S on the vLLM decode worker handler."""

import asyncio
import gc
import weakref

import pytest

from dynamo.common.utils.deferred_release import DEFER_PROMPT_FREE_ENV
from dynamo.vllm import handlers
from dynamo.vllm.handlers import DecodeWorkerHandler

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


class _Prompt(list):
    """A list that can be weakly referenced, standing in for the token ids."""


class _StubHandler(DecodeWorkerHandler):
    """A decode handler whose `generate` streams fixed chunks and records its close."""

    def __init__(self, delay: float):
        self._defer_prompt_free_s = delay
        self.inner_closed = False

    async def generate(self, request, context):
        try:
            for chunk in ("a", "b", "c"):
                yield chunk
        finally:
            self.inner_closed = True


def _construct(monkeypatch) -> DecodeWorkerHandler:
    monkeypatch.setattr(
        handlers.BaseWorkerHandler, "__init__", lambda self, *a, **k: None
    )
    return DecodeWorkerHandler(None, None, None, None)


@pytest.mark.parametrize("value", [None, "0"])
def test_generate_is_not_wrapped_by_default(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(DEFER_PROMPT_FREE_ENV, raising=False)
    else:
        monkeypatch.setenv(DEFER_PROMPT_FREE_ENV, value)
    handler = _construct(monkeypatch)
    assert "generate" not in vars(handler)
    assert handler.generate.__func__ is DecodeWorkerHandler.generate


def test_generate_is_wrapped_when_enabled(monkeypatch):
    monkeypatch.setenv(DEFER_PROMPT_FREE_ENV, "0.02")
    handler = _construct(monkeypatch)
    assert handler._defer_prompt_free_s == 0.02
    assert handler.generate.__func__ is (
        DecodeWorkerHandler._generate_deferring_prompt_free
    )


@pytest.mark.asyncio
async def test_prompt_outlives_the_stream_and_is_freed_after_the_delay():
    handler = _StubHandler(0.05)
    token_ids = _Prompt(range(1000))
    ref = weakref.ref(token_ids)
    request = {"token_ids": token_ids}
    del token_ids
    chunks = [
        chunk async for chunk in handler._generate_deferring_prompt_free(request, None)
    ]
    assert chunks == ["a", "b", "c"]
    assert handler.inner_closed
    del request
    gc.collect()
    assert ref() is not None
    await asyncio.sleep(0.15)
    gc.collect()
    assert ref() is None


@pytest.mark.asyncio
async def test_closing_the_stream_closes_the_inner_stream_at_once():
    handler = _StubHandler(0.05)
    stream = handler._generate_deferring_prompt_free({"token_ids": [1, 2]}, None)
    assert await stream.__anext__() == "a"
    await stream.aclose()
    assert handler.inner_closed
