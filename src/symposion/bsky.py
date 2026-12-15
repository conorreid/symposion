"""Bluesky ATProto client for Ordos Research (`@ordosresearch.com`) and Symposion Shrine (`@shrine.ordosresearch.com`).

Reads credentials from `~/.config/ordos/bsky.env` (default `lab`) or `~/.config/ordos/shrine_bsky.env` (`shrine`).
Supports posting text with automatic UTF-8 byte-indexed URL and @mention facets, optional image attachment,
and profile updates.
"""

from __future__ import annotations

import datetime as dt
import json
import mimetypes
import re
import urllib.request
from pathlib import Path
from typing import Any

ENV_PATHS = {
    "lab": Path.home() / ".config/ordos/bsky.env",
    "shrine": Path.home() / ".config/ordos/shrine_bsky.env",
}


def _read_env(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        if s.startswith("export "):
            s = s[7:].strip()
        k, v = s.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def xrpc(
    pds_url: str,
    method: str,
    nsid: str,
    body: Any = None,
    auth: str = "",
    content_type: str = "application/json",
    timeout: int = 25,
) -> dict[str, Any]:
    url = f"{pds_url.rstrip('/')}/xrpc/{nsid}"
    if body is None:
        data: bytes | None = None
    elif isinstance(body, (bytes, bytearray)):
        data = bytes(body)
    else:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    hdrs = {"User-Agent": "OrdosResearch-Symposion/0.1"}
    if data is not None:
        hdrs["Content-Type"] = content_type
    if auth:
        hdrs["Authorization"] = auth
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def _extract_facets(text: str) -> list[dict[str, Any]]:
    facets: list[dict[str, Any]] = []
    for m in re.finditer(r"https?://[^\s)\]>]+", text):
        url = m.group(0).rstrip(".,!?;:")
        start_b = len(text[: m.start()].encode("utf-8"))
        end_b = start_b + len(url.encode("utf-8"))
        facets.append({
            "index": {"byteStart": start_b, "byteEnd": end_b},
            "features": [{"$type": "app.bsky.richtext.facet#link", "uri": url}],
        })
    return facets


def create_session(account: str = "shrine") -> tuple[str, str, str]:
    creds = _read_env(ENV_PATHS[account])
    pds_url = creds.get("BLUESKY_PDS_URL") or "https://pds.feraldaemon.com"
    ident = creds.get("BLUESKY_HANDLE") or creds.get("BLUESKY_DID")
    pw = creds.get("BLUESKY_APP_PASSWORD")
    if not ident or not pw:
        raise RuntimeError(f"Missing BLUESKY_HANDLE/BLUESKY_APP_PASSWORD in {ENV_PATHS[account]}")
    sess = xrpc(pds_url, "POST", "com.atproto.server.createSession", {"identifier": ident, "password": pw})
    return pds_url, sess["did"], sess["accessJwt"]


def post_text(
    text: str,
    *,
    account: str = "shrine",
    image_path: Path | None = None,
    image_alt: str = "",
) -> dict[str, Any]:
    """Publish a Bluesky post (<=300 chars) with clickable URL facets and optional PNG/JPEG image."""
    pds_url, did, jwt = create_session(account)
    clean = text.strip()
    if len(clean) > 300:
        clean = clean[:297].rstrip() + "..."
    record: dict[str, Any] = {
        "$type": "app.bsky.feed.post",
        "text": clean,
        "createdAt": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    }
    facets = _extract_facets(clean)
    if facets:
        record["facets"] = facets
    if image_path and image_path.exists():
        ctype = mimetypes.guess_type(str(image_path))[0] or "image/png"
        blob = xrpc(
            pds_url,
            "POST",
            "com.atproto.repo.uploadBlob",
            image_path.read_bytes(),
            auth=f"Bearer {jwt}",
            content_type=ctype,
        )["blob"]
        record["embed"] = {
            "$type": "app.bsky.embed.images",
            "images": [{"image": blob, "alt": image_alt[:1000]}],
        }
    return xrpc(
        pds_url,
        "POST",
        "com.atproto.repo.createRecord",
        {"repo": did, "collection": "app.bsky.feed.post", "record": record},
        auth=f"Bearer {jwt}",
    )


def update_profile(
    display_name: str,
    description: str,
    *,
    avatar_path: Path | None = None,
    account: str = "shrine",
) -> dict[str, Any]:
    pds_url, did, jwt = create_session(account)
    record: dict[str, Any] = {
        "$type": "app.bsky.actor.profile",
        "displayName": display_name[:64],
        "description": description[:256],
    }
    if avatar_path and avatar_path.exists():
        ctype = mimetypes.guess_type(str(avatar_path))[0] or "image/png"
        blob = xrpc(
            pds_url,
            "POST",
            "com.atproto.repo.uploadBlob",
            avatar_path.read_bytes(),
            auth=f"Bearer {jwt}",
            content_type=ctype,
        )["blob"]
        record["avatar"] = blob
    return xrpc(
        pds_url,
        "POST",
        "com.atproto.repo.putRecord",
        {"repo": did, "collection": "app.bsky.actor.profile", "rkey": "self", "record": record},
        auth=f"Bearer {jwt}",
    )
