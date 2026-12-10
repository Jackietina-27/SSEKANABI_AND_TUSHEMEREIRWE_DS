"""Shared HTTP helpers: retry with backoff, and a generic User-Agent.

Both of this project's data APIs returned transient HTTP 502s during testing,
on different runs. Every network call therefore goes through fetch_json() or
fetch_bytes(), which retry with exponential backoff rather than aborting a
long collection run on one bad response.
"""

from __future__ import annotations

import time
from typing import Any

import requests

from config import USER_AGENT

DEFAULT_TIMEOUT = 90
DEFAULT_TRIES = 4


def _headers() -> dict[str, str]:
    return {"User-Agent": USER_AGENT, "Accept": "application/json"}


def fetch_json(
    url: str,
    params: dict[str, Any] | None = None,
    tries: int = DEFAULT_TRIES,
    timeout: int = DEFAULT_TIMEOUT,
    quiet: bool = False,
) -> dict | None:
    """GET `url` and parse JSON. Returns None if every attempt fails."""
    delay = 2.0
    for attempt in range(1, tries + 1):
        try:
            resp = requests.get(
                url, params=params, headers=_headers(), timeout=timeout
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001 - deliberately broad
            if not quiet:
                print(f"    attempt {attempt}/{tries} failed: {type(exc).__name__}")
            if attempt == tries:
                return None
            time.sleep(delay)
            delay *= 2
    return None


def fetch_bytes(
    url: str,
    tries: int = DEFAULT_TRIES,
    timeout: int = 300,
) -> bytes | None:
    """GET `url` and return raw bytes, following redirects.

    HDX answers its download URLs with a 302 to a signed S3 URL. Without
    redirect-following you receive a ~1.5 KB HTML stub that parses as a
    one-column CSV, which is a silent and confusing failure.
    """
    delay = 2.0
    for attempt in range(1, tries + 1):
        try:
            resp = requests.get(
                url,
                headers={"User-Agent": USER_AGENT},
                timeout=timeout,
                allow_redirects=True,
            )
            resp.raise_for_status()
            return resp.content
        except Exception as exc:  # noqa: BLE001
            print(f"    attempt {attempt}/{tries} failed: {type(exc).__name__}")
            if attempt == tries:
                return None
            time.sleep(delay)
            delay *= 2
    return None
