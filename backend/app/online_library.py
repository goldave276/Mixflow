from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from .config import settings

OnlineProvider = Literal["audius", "jamendo", "freesound"]

_VALID_TRACK_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_AUDIUS_DISCOVERY_FALLBACK = "https://discoveryprovider.audius.co"
_AUDIUS_CACHE: dict[str, Any] = {"host": None, "expires_at": 0.0}


class OnlineLibraryError(RuntimeError):
    """Erreur réseau ou validation lors de l'accès au catalogue audio en ligne."""


@dataclass(frozen=True)
class OnlineTrackItem:
    provider: OnlineProvider
    track_id: str
    title: str
    artist: str
    duration_sec: float
    genre: str | None
    bpm: float | None
    license: str
    stream_url: str
    artwork_url: str | None
    source_url: str | None
    mime_type: str = "audio/mpeg"


def _http_get_json(url: str, timeout: float = 8.0) -> Any:
    req = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "MixFlow/1.0 (+https://github.com/Riotlagrinta)",
        },
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except (HTTPError, URLError, OSError, TimeoutError) as err:
        raise OnlineLibraryError(f"Requête catalogue échouée : {err}") from err
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise OnlineLibraryError("Réponse JSON catalogue invalide") from err


def _http_get_bytes(url: str, max_bytes: int, timeout: float = 25.0) -> tuple[bytes, str]:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise OnlineLibraryError("URL de flux invalide")
    req = Request(
        url,
        headers={
            "User-Agent": "MixFlow/1.0 (+https://github.com/Riotlagrinta)",
        },
    )
    chunks: list[bytes] = []
    total = 0
    try:
        with urlopen(req, timeout=timeout) as resp:
            content_type = (resp.headers.get("Content-Type") or "audio/mpeg").split(";")[0].strip()
            while True:
                block = resp.read(256 * 1024)
                if not block:
                    break
                total += len(block)
                if total > max_bytes:
                    raise OnlineLibraryError("Flux audio trop volumineux")
                chunks.append(block)
    except (HTTPError, URLError, OSError, TimeoutError) as err:
        raise OnlineLibraryError(f"Téléchargement flux impossible : {err}") from err
    if total == 0:
        raise OnlineLibraryError("Flux audio vide")
    return b"".join(chunks), content_type or "audio/mpeg"


def _resolve_audius_host() -> str:
    now = time.monotonic()
    cached = _AUDIUS_CACHE.get("host")
    if isinstance(cached, str) and now < float(_AUDIUS_CACHE.get("expires_at", 0.0)):
        return cached
    try:
        payload = _http_get_json("https://api.audius.co", timeout=4.0)
        hosts = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(hosts, list):
            for candidate in hosts:
                if isinstance(candidate, str) and candidate.startswith("https://"):
                    host = candidate.rstrip("/")
                    _AUDIUS_CACHE["host"] = host
                    _AUDIUS_CACHE["expires_at"] = now + 600.0
                    return host
    except OnlineLibraryError:
        pass
    return _AUDIUS_DISCOVERY_FALLBACK


def _search_audius(query: str, limit: int) -> list[OnlineTrackItem]:
    host = _resolve_audius_host()
    qs = urlencode({"query": query, "limit": limit, "app_name": "MixFlow"})
    payload = _http_get_json(f"{host}/v1/tracks/search?{qs}")
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return []
    items: list[OnlineTrackItem] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        track_id = str(row.get("id") or "").strip()
        title = str(row.get("title") or "").strip()
        if not _VALID_TRACK_ID_RE.match(track_id) or not title:
            continue
        user = row.get("user") if isinstance(row.get("user"), dict) else {}
        artist = str(user.get("name") or user.get("handle") or "Artiste Audius").strip()
        duration = float(row.get("duration") or 0.0)
        if duration <= 0:
            continue
        artwork = row.get("artwork") if isinstance(row.get("artwork"), dict) else {}
        artwork_url = artwork.get("480x480") or artwork.get("150x150")
        permalink = row.get("permalink")
        items.append(
            OnlineTrackItem(
                provider="audius",
                track_id=track_id,
                title=title,
                artist=artist,
                duration_sec=duration,
                genre=str(row.get("genre") or "") or None,
                bpm=None,
                license="Audius Stream (Artist Rights)",
                stream_url=f"{host}/v1/tracks/{track_id}/stream?app_name=MixFlow",
                artwork_url=str(artwork_url) if isinstance(artwork_url, str) else None,
                source_url=(
                    f"https://audius.co{permalink}"
                    if isinstance(permalink, str) and permalink.startswith("/")
                    else None
                ),
            )
        )
    return items[:limit]


def _search_jamendo(query: str, limit: int) -> list[OnlineTrackItem]:
    client_id = settings.jamendo_client_id
    if not client_id:
        return []
    qs = urlencode({
        "client_id": client_id,
        "format": "json",
        "limit": limit,
        "search": query,
        "audioformat": "mp32",
        "include": "musicinfo",
    })
    payload = _http_get_json(f"https://api.jamendo.com/v3.0/tracks/?{qs}")
    rows = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return []
    items: list[OnlineTrackItem] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        track_id = str(row.get("id") or "").strip()
        title = str(row.get("name") or "").strip()
        stream_url = str(row.get("audio") or "").strip()
        if not _VALID_TRACK_ID_RE.match(track_id) or not title or not stream_url.startswith("http"):
            continue
        duration = float(row.get("duration") or 0.0)
        if duration <= 0:
            continue
        musicinfo = row.get("musicinfo") if isinstance(row.get("musicinfo"), dict) else {}
        tags = musicinfo.get("tags") if isinstance(musicinfo.get("tags"), dict) else {}
        genres = tags.get("genres") if isinstance(tags.get("genres"), list) else []
        items.append(
            OnlineTrackItem(
                provider="jamendo",
                track_id=track_id,
                title=title,
                artist=str(row.get("artist_name") or "Artiste Jamendo").strip(),
                duration_sec=duration,
                genre=str(genres[0]) if genres else None,
                bpm=None,
                license=str(row.get("license_ccurl") or "Creative Commons (Jamendo)"),
                stream_url=stream_url,
                artwork_url=str(row.get("album_image") or "") or None,
                source_url=str(row.get("shareurl") or "") or None,
            )
        )
    return items[:limit]


def _search_freesound(query: str, limit: int) -> list[OnlineTrackItem]:
    token = settings.freesound_api_key
    if not token:
        return []
    qs = urlencode({
        "query": query,
        "page_size": limit,
        "fields": "id,name,username,duration,license,previews,tags,url",
        "token": token,
    })
    payload = _http_get_json(f"https://freesound.org/apiv2/search/text/?{qs}")
    rows = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return []
    items: list[OnlineTrackItem] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        track_id = str(row.get("id") or "").strip()
        title = str(row.get("name") or "").strip()
        previews = row.get("previews") if isinstance(row.get("previews"), dict) else {}
        stream_url = str(previews.get("preview-hq-mp3") or previews.get("preview-lq-mp3") or "").strip()
        if not _VALID_TRACK_ID_RE.match(track_id) or not title or not stream_url.startswith("http"):
            continue
        duration = float(row.get("duration") or 0.0)
        if duration <= 0:
            continue
        tags = row.get("tags") if isinstance(row.get("tags"), list) else []
        items.append(
            OnlineTrackItem(
                provider="freesound",
                track_id=track_id,
                title=title,
                artist=str(row.get("username") or "Freesound").strip(),
                duration_sec=duration,
                genre=str(tags[0]) if tags else "Sample",
                bpm=None,
                license=str(row.get("license") or "Creative Commons (Freesound)"),
                stream_url=stream_url,
                artwork_url=None,
                source_url=str(row.get("url") or "") or None,
            )
        )
    return items[:limit]


def enabled_providers() -> list[OnlineProvider]:
    providers: list[OnlineProvider] = ["audius"]
    if settings.jamendo_client_id:
        providers.append("jamendo")
    if settings.freesound_api_key:
        providers.append("freesound")
    return providers


def search_online_tracks(
    query: str,
    provider: Literal["all", "audius", "jamendo", "freesound"] = "all",
    limit: int = 12,
) -> list[OnlineTrackItem]:
    clean_query = query.strip()
    if not clean_query:
        raise OnlineLibraryError("La recherche ne peut pas être vide")
    bounded_limit = max(1, min(30, int(limit)))

    results: list[OnlineTrackItem] = []
    targets: list[OnlineProvider]
    if provider == "all":
        targets = enabled_providers()
    else:
        targets = [provider]

    errors: list[str] = []
    per_source = bounded_limit if len(targets) == 1 else max(4, (bounded_limit + len(targets) - 1) // len(targets))
    for target in targets:
        try:
            if target == "audius":
                results.extend(_search_audius(clean_query, per_source))
            elif target == "jamendo":
                results.extend(_search_jamendo(clean_query, per_source))
            elif target == "freesound":
                results.extend(_search_freesound(clean_query, per_source))
        except OnlineLibraryError as err:
            errors.append(f"{target}: {err}")

    if not results and errors:
        raise OnlineLibraryError("; ".join(errors))
    return results[:bounded_limit]


def _resolve_stream_target(provider: OnlineProvider, track_id: str) -> tuple[str, str]:
    """Résout l'URL de stream officielle côté serveur (prévention SSRF stricte)."""
    if not _VALID_TRACK_ID_RE.match(track_id):
        raise OnlineLibraryError("Identifiant de piste invalide")

    if provider == "audius":
        host = _resolve_audius_host()
        return f"{host}/v1/tracks/{track_id}/stream?app_name=MixFlow", "Audius Stream (Artist Rights)"

    if provider == "jamendo":
        if not settings.jamendo_client_id:
            raise OnlineLibraryError("JAMENDO_CLIENT_ID non configuré")
        qs = urlencode({
            "client_id": settings.jamendo_client_id,
            "format": "json",
            "id": track_id,
            "audioformat": "mp32",
        })
        payload = _http_get_json(f"https://api.jamendo.com/v3.0/tracks/?{qs}")
        rows = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(rows, list) or not rows:
            raise OnlineLibraryError("Piste Jamendo introuvable")
        row = rows[0]
        stream_url = str(row.get("audio") or "")
        if not stream_url.startswith("https://") and not stream_url.startswith("http://"):
            raise OnlineLibraryError("Flux Jamendo indisponible")
        return stream_url, str(row.get("license_ccurl") or "Creative Commons (Jamendo)")

    if provider == "freesound":
        if not settings.freesound_api_key:
            raise OnlineLibraryError("FREESOUND_API_KEY non configuré")
        qs = urlencode({"token": settings.freesound_api_key})
        payload = _http_get_json(f"https://freesound.org/apiv2/sounds/{track_id}/?{qs}")
        previews = payload.get("previews") if isinstance(payload, dict) else None
        if not isinstance(previews, dict):
            raise OnlineLibraryError("Son Freesound introuvable")
        stream_url = str(previews.get("preview-hq-mp3") or previews.get("preview-lq-mp3") or "")
        if not stream_url.startswith("https://") and not stream_url.startswith("http://"):
            raise OnlineLibraryError("Flux Freesound indisponible")
        return stream_url, str(payload.get("license") or "Creative Commons (Freesound)")

    raise OnlineLibraryError(f"Fournisseur non supporté : {provider}")


def fetch_online_audio(
    provider: OnlineProvider,
    track_id: str,
    max_bytes: int | None = None,
    provenance_log: Path | None = None,
) -> tuple[bytes, str, str]:
    """Télécharge un flux audio validé depuis un catalogue officiel."""
    stream_url, license_label = _resolve_stream_target(provider, track_id)
    limit = min(int(max_bytes or settings.max_upload_bytes), 80 * 1024 * 1024)
    audio_bytes, mime_type = _http_get_bytes(stream_url, max_bytes=limit)

    if provenance_log is not None:
        try:
            provenance_log.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "provider": provider,
                "track_id": track_id,
                "license": license_label,
                "bytes": len(audio_bytes),
                "fetched_at": time.time(),
            }
            with provenance_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass

    return audio_bytes, mime_type, license_label
