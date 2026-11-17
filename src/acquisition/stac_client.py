"""Thin STAC helpers (Microsoft Planetary Computer) with retries and re-signing."""
from __future__ import annotations

import time
from typing import Callable, TypeVar

import planetary_computer as pc
import pystac_client

T = TypeVar("T")

PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def open_catalog(url: str = PC_STAC):
    return pystac_client.Client.open(url, modifier=pc.sign_inplace)


def with_retries(fn: Callable[[], T], n: int = 5, base_delay: float = 2.0, on_retry: Callable | None = None) -> T:
    last = None
    for k in range(n):
        try:
            return fn()
        except Exception as e:  # network / SAS-token expiry / transient HTTP errors
            last = e
            if on_retry:
                on_retry(k, e)
            time.sleep(base_delay * 2 ** k)
    raise RuntimeError(f"failed after {n} attempts: {last}") from last


def signed_href(item, asset: str) -> str:
    return pc.sign(item).assets[asset].href
