# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deferred release of a request's prompt objects at the end of its stream.

A long prompt's token ids are one Python list of ISL ints (and the request
dict, the preprocess result and the engine prompt that hold it). Dropping the
last reference when a response ends frees them on the stream-end path, which
the client waits on. With ``DYN_DEFER_PROMPT_FREE_S`` set to a delay in seconds
(> 0), the frontend's vLLM chat processor and the vLLM decode worker keep those
objects until that much later on the event loop instead. Unset or 0 keeps the
current behaviour.

Measured on the served K3.1 C1 point (decode worker and frontend, 120K-token
prompt): stream-end tail 6.4 -> 4.0 ms at 0.02 s; a 1.6K-token prompt is
unchanged, and releasing on the next loop turn (no delay) was 1 ms worse than
0.02 s.
"""

import asyncio
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

DEFER_PROMPT_FREE_ENV = "DYN_DEFER_PROMPT_FREE_S"


def defer_prompt_free_seconds() -> float:
    """The configured delay in seconds; 0 when unset, invalid or not positive."""
    raw = os.environ.get(DEFER_PROMPT_FREE_ENV)
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Ignoring %s=%r: not a number", DEFER_PROMPT_FREE_ENV, raw)
        return 0.0
    return value if value > 0 and value != float("inf") else 0.0


class DeferredRelease:
    """Holds objects past the end of a stream and drops them ``delay`` seconds later."""

    __slots__ = ("_delay", "_objects")

    def __init__(self, delay: float):
        self._delay = delay
        self._objects: list[Any] = []

    @classmethod
    def from_env(cls) -> "DeferredRelease | None":
        """A holder when ``DYN_DEFER_PROMPT_FREE_S`` > 0, else ``None``."""
        delay = defer_prompt_free_seconds()
        return cls(delay) if delay > 0 else None

    def hold(self, *objects: Any) -> None:
        self._objects.extend(obj for obj in objects if obj is not None)

    def __len__(self) -> int:
        return len(self._objects)

    def release_later(self) -> None:
        """Drop the held objects ``delay`` seconds from now on the running loop,
        or now when there is no running loop."""
        if not self._objects:
            return
        objects, self._objects = self._objects, []
        try:
            asyncio.get_running_loop().call_later(self._delay, objects.clear)
        except RuntimeError:
            objects.clear()
