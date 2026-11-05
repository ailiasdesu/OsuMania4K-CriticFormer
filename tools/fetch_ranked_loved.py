"""Fetch the official Ranked/Loved osu!mania beatmapset index.

Uses an osu! OAuth access token (client credentials is sufficient for public
metadata) and the official /beatmapsets/search endpoint.  Requests are
rate-limited to respect the osu!api terms of use, and every page is cached in
one JSON index for local matching.  This does not download audio.

Usage:
    python tools/fetch_ranked_loved.py --token-file data/secrets/osu_token.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://osu.ppy.sh/api/v2/beatmapsets/search"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "manifests" / "official_mania_ranked_loved_index.json"
DEFAULT_TOKEN = PROJECT_ROOT / "data" / "secrets" / "osu_token.json"


def _load_token(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"OAuth token file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    token = payload.get("access_token")
    if not token:
        raise ValueError(f"no access_token in {path}")
    expires_at = payload.get("expires_at")
    if expires_at is not None and float(expires_at) <= time.time():
        raise RuntimeError("osu! access token has expired; create a new token file")
    return str(token)


def _request_json(url: str, token: str, timeout: int = 30) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "User-Agent": "CriticFormer-local-training/1.0",
            "x-api-version": "20240529",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _fetch_status(status: str, token: str, sets: dict[str, Any], beatmaps: dict[str, Any],
                  rate_seconds: float, max_pages: int) -> int:
    params = {"m": 3, "s": status, "nsfw": "false"}
    cursor_string: Optional[str] = None
    page = 0
    started = time.perf_counter()
    while page < max_pages:
        page += 1
        page_params = dict(params)
        if cursor_string:
            page_params["cursor_string"] = cursor_string
        url = BASE_URL + "?" + urllib.parse.urlencode(page_params)
        attempt = 0
        while True:
            attempt += 1
            try:
                payload = _request_json(url, token)
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and attempt <= 5:
                    retry_after = float(exc.headers.get("Retry-After", "10") or 10)
                    print(f"[fetch] {status} HTTP 429; sleeping {retry_after:.1f}s", flush=True)
                    time.sleep(retry_after)
                    continue
                raise
            except urllib.error.URLError as exc:
                if attempt <= 5:
                    print(f"[fetch] {status} network error {exc!r}; retrying", flush=True)
                    time.sleep(5.0 * attempt)
                    continue
                raise
        batch = payload.get("beatmapsets") or []
        for beatmapset in batch:
            set_id = beatmapset.get("id")
            if set_id is None:
                continue
            set_record = {
                "beatmapset_id": int(set_id),
                "title": beatmapset.get("title") or "",
                "artist": beatmapset.get("artist") or "",
                "creator": beatmapset.get("creator") or "",
                "status": beatmapset.get("status") or status,
                "ranked_date": beatmapset.get("ranked_date"),
                "loved_date": beatmapset.get("loved_date"),
                "rating": beatmapset.get("rating"),
                "favourite_count": beatmapset.get("favourite_count"),
                "play_count": beatmapset.get("play_count"),
            }
            sets[str(set_id)] = set_record
            for beatmap in beatmapset.get("beatmaps") or []:
                beatmap_id = beatmap.get("id")
                cs = beatmap.get("cs")
                mode = beatmap.get("mode")
                if beatmap_id is None:
                    continue
                if mode != "mania" or cs is None:
                    continue
                try:
                    cs_value = float(cs)
                except (TypeError, ValueError):
                    continue
                if abs(cs_value - 4.0) > 1e-6:
                    continue
                beatmaps[str(beatmap_id)] = {
                    "beatmap_id": int(beatmap_id),
                    "beatmapset_id": int(set_id),
                    "status": beatmap.get("status") or set_record["status"],
                    "mode": mode,
                    "cs": cs_value,
                    "difficulty_rating": beatmap.get("difficulty_rating"),
                    "version": beatmap.get("version") or "",
                }
        total = payload.get("total")
        cursor_string = payload.get("cursor_string")
        elapsed = time.perf_counter() - started
        print(
            f"[fetch] {status} page={page} sets={len(batch)} total_local_sets={len(sets)} "
            f"total_4k_beatmaps={len(beatmaps)} api_total={total} elapsed={elapsed:.1f}s",
            flush=True,
        )
        if not cursor_string or not batch:
            break
        # A fixed pause between pages keeps us below the documented rate limit
        # even when individual requests are fast.
        time.sleep(max(0.9, float(rate_seconds)))
    return page


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch official Ranked/Loved mania metadata index")
    parser.add_argument("--token-file", default=str(DEFAULT_TOKEN))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--rate-seconds", type=float, default=1.05)
    parser.add_argument("--max-pages-per-status", type=int, default=500)
    args = parser.parse_args(argv)
    token = _load_token(Path(args.token_file))
    sets: dict[str, Any] = {}
    beatmaps: dict[str, Any] = {}
    pages = {"ranked": 0, "loved": 0}
    for status in ("ranked", "loved"):
        pages[status] = _fetch_status(
            status,
            token,
            sets,
            beatmaps,
            rate_seconds=max(0.9, float(args.rate_seconds)),
            max_pages=int(args.max_pages_per_status),
        )
    output = Path(args.output)
    if not output.is_absolute():
        output = (PROJECT_ROOT / output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "source": "osu!api v2 /beatmapsets/search",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "pages": pages,
        "set_count": len(sets),
        "four_k_beatmap_count": len(beatmaps),
        "sets": sets,
        "beatmaps": beatmaps,
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] sets={len(sets)} 4K beatmaps={len(beatmaps)} -> {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
