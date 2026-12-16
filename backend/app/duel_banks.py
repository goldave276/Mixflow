"""Partitionnement déterministe et strictement disjoint de bancs de duels DJ.

Garantit :
- 0 morceau partagé entre le banc de calibration (20) et le banc de validation (30),
- plafonnement strict à <= 20 % d'une même paire et <= 20 % d'un même artiste par banc,
- vérification de diversité d'au moins 2 genres hors Afrobeats/Amapiano lorsque des
  métadonnées de genre sont fournies.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

AFRO_GENRES: frozenset[str] = frozenset(
    {
        "afrobeat",
        "afrobeats",
        "afro-beats",
        "afro beat",
        "amapiano",
    }
)


@dataclass(frozen=True)
class BankTrack:
    track_id: str
    artist: str
    genre: str | None = None
    path: str | None = None
    title: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "track_id": self.track_id,
            "artist": self.artist,
            "genre": self.genre,
            "path": self.path,
            "title": self.title,
        }


@dataclass(frozen=True)
class DuelBankSplit:
    calibration_tracks: tuple[str, ...]
    validation_tracks: tuple[str, ...]
    calibration_pairs: tuple[tuple[dict[str, str | None], dict[str, str | None]], ...]
    validation_pairs: tuple[tuple[dict[str, str | None], dict[str, str | None]], ...]
    metadata: dict[str, object]

    def to_json(self) -> dict[str, object]:
        return {
            "calibration_tracks": list(self.calibration_tracks),
            "validation_tracks": list(self.validation_tracks),
            "calibration_pairs": [[a, b] for a, b in self.calibration_pairs],
            "validation_pairs": [[a, b] for a, b in self.validation_pairs],
            "metadata": self.metadata,
        }


def _sha256_rank(seed: str, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()


def _normalize_text(value: object) -> str:
    return " ".join(str(value or "").strip().lower().split())


def _normalize_track(raw: object) -> BankTrack:
    if isinstance(raw, BankTrack):
        return raw
    if isinstance(raw, (str, Path)):
        raw_str = str(raw)
        stem = Path(raw_str).stem
        if " - " in stem:
            inferred_artist, inferred_title = stem.split(" - ", 1)
        else:
            inferred_artist, inferred_title = stem, stem
        return BankTrack(
            track_id=raw_str,
            artist=_normalize_text(inferred_artist) or raw_str.lower(),
            genre=None,
            path=raw_str,
            title=inferred_title.strip() or stem,
        )
    if isinstance(raw, Mapping):
        raw_id = raw.get("track_id") or raw.get("id") or raw.get("path") or raw.get("title")
        if not raw_id:
            raise ValueError("Chaque piste doit définir track_id, id, path ou title.")
        track_id = str(raw_id)
        path_val = raw.get("path")
        title_val = raw.get("title") or (Path(str(path_val)).stem if path_val else track_id)
        artist_val = raw.get("artist")
        if not artist_val and isinstance(title_val, str) and " - " in title_val:
            artist_val = title_val.split(" - ", 1)[0]
        artist_norm = _normalize_text(artist_val) or track_id.lower()
        raw_genre = raw.get("genre")
        genre_norm = _normalize_text(raw_genre) if raw_genre is not None and str(raw_genre).strip() else None
        return BankTrack(
            track_id=track_id,
            artist=artist_norm,
            genre=genre_norm,
            path=str(path_val) if path_val is not None else None,
            title=str(title_val) if title_val is not None else None,
        )
    raise TypeError(f"Format de piste non supporté: {type(raw).__name__}")


def _extract_pair_item(raw: object) -> tuple[BankTrack, BankTrack] | None:
    if isinstance(raw, (tuple, list)) and len(raw) == 2:
        return _normalize_track(raw[0]), _normalize_track(raw[1])
    if isinstance(raw, Mapping):
        if "track_a" in raw and "track_b" in raw:
            return _normalize_track(raw["track_a"]), _normalize_track(raw["track_b"])
        if "a" in raw and "b" in raw:
            return _normalize_track(raw["a"]), _normalize_track(raw["b"])
        if "path_a" in raw and "path_b" in raw:
            return (
                _normalize_track(
                    {
                        "track_id": raw["path_a"],
                        "path": raw["path_a"],
                        "artist": raw.get("artist_a"),
                        "genre": raw.get("genre_a"),
                    }
                ),
                _normalize_track(
                    {
                        "track_id": raw["path_b"],
                        "path": raw["path_b"],
                        "artist": raw.get("artist_b"),
                        "genre": raw.get("genre_b"),
                    }
                ),
            )
    return None


def _is_non_afro_genre(genre: str | None) -> bool:
    return bool(genre) and genre not in AFRO_GENRES


def _partition_tracks_sha256(
    tracks: Sequence[BankTrack],
    calibration_size: int,
    validation_size: int,
    seed: str,
) -> tuple[list[BankTrack], list[BankTrack]]:
    if len(tracks) < 4:
        raise ValueError("Au moins 4 morceaux distincts sont requis pour constituer deux bancs disjoints.")
    ratio_cal = float(calibration_size) / float(calibration_size + validation_size)
    non_afro_tracks = sorted(
        (t for t in tracks if _is_non_afro_genre(t.genre)),
        key=lambda t: _sha256_rank(seed, f"track:{t.track_id}"),
    )
    afro_or_untagged = sorted(
        (t for t in tracks if not _is_non_afro_genre(t.genre)),
        key=lambda t: _sha256_rank(seed, f"track:{t.track_id}"),
    )

    cal: list[BankTrack] = []
    val: list[BankTrack] = []
    if non_afro_tracks:
        by_genre: dict[str, list[BankTrack]] = {}
        for trk in non_afro_tracks:
            by_genre.setdefault(trk.genre or "", []).append(trk)
        for _, group in sorted(by_genre.items()):
            if len(group) == 1:
                if len(cal) <= len(val):
                    cal.append(group[0])
                else:
                    val.append(group[0])
            else:
                n_cal_g = max(1, min(len(group) - 1, round(len(group) * ratio_cal)))
                cal.extend(group[:n_cal_g])
                val.extend(group[n_cal_g:])

    total_cal_target = max(2, min(len(tracks) - 2, round(len(tracks) * ratio_cal)))
    need_cal = max(0, total_cal_target - len(cal))
    cal.extend(afro_or_untagged[:need_cal])
    val.extend(afro_or_untagged[need_cal:])
    return cal, val


def _select_bank_pairs(
    candidates: Sequence[tuple[BankTrack, BankTrack]],
    target_size: int,
    max_pair_ratio: float,
    max_artist_ratio: float,
    has_genres: bool,
    seed: str,
    bank_name: str,
) -> list[tuple[BankTrack, BankTrack]]:
    if target_size <= 0:
        return []
    distinct_pairs = [
        (a, b) for a, b in candidates if a.track_id != b.track_id
    ]
    if not distinct_pairs:
        raise ValueError(f"Aucune paire valide disponible pour le banc {bank_name}.")

    max_pair_count = max(1, math.floor(target_size * max_pair_ratio))
    max_artist_count = max(1, math.floor(target_size * max_artist_ratio))

    ranked = sorted(
        distinct_pairs,
        key=lambda ab: _sha256_rank(seed, f"{bank_name}:{ab[0].track_id}->{ab[1].track_id}"),
    )

    # Prioriser la couverture d'au moins 2 genres hors Afrobeats/Amapiano avant de remplir.
    ordered_candidates: list[tuple[BankTrack, BankTrack]] = []
    seen_non_afro_genres: set[str] = set()
    used_indices: set[int] = set()
    if has_genres:
        for idx, (a, b) in enumerate(ranked):
            new_genres = {g for g in (a.genre, b.genre) if _is_non_afro_genre(g) and g not in seen_non_afro_genres}
            if new_genres:
                ordered_candidates.append((a, b))
                used_indices.add(idx)
                seen_non_afro_genres.update(g for g in new_genres if g is not None)
    for idx, pair_item in enumerate(ranked):
        if idx not in used_indices:
            ordered_candidates.append(pair_item)

    selected: list[tuple[BankTrack, BankTrack]] = []
    pair_counts: dict[tuple[str, str], int] = {}
    artist_counts: dict[str, int] = {}

    def _pair_key(a: BankTrack, b: BankTrack) -> tuple[str, str]:
        return (a.track_id, b.track_id) if a.track_id <= b.track_id else (b.track_id, a.track_id)

    for a, b in ordered_candidates:
        if len(selected) >= target_size:
            break
        pk = _pair_key(a, b)
        if pair_counts.get(pk, 0) >= max_pair_count:
            continue
        if a.artist == b.artist:
            if artist_counts.get(a.artist, 0) + 1 > max_artist_count:
                continue
        else:
            if artist_counts.get(a.artist, 0) >= max_artist_count:
                continue
            if artist_counts.get(b.artist, 0) >= max_artist_count:
                continue
        selected.append((a, b))
        pair_counts[pk] = pair_counts.get(pk, 0) + 1
        if a.artist == b.artist:
            artist_counts[a.artist] = artist_counts.get(a.artist, 0) + 1
        else:
            artist_counts[a.artist] = artist_counts.get(a.artist, 0) + 1
            artist_counts[b.artist] = artist_counts.get(b.artist, 0) + 1

    if len(selected) < target_size:
        raise ValueError(
            f"Banc {bank_name} incomplet ({len(selected)}/{target_size}) sous plafond "
            f"paire<={max_pair_ratio:.0%} / artiste<={max_artist_ratio:.0%}."
        )
    worst_pair_ratio = max(pair_counts.values()) / len(selected)
    worst_artist_ratio = max(artist_counts.values()) / len(selected)
    if worst_pair_ratio > max_pair_ratio + 1e-9:
        raise ValueError(f"Banc {bank_name} dépasse le plafond de répétition de paire ({worst_pair_ratio:.2%}).")
    if worst_artist_ratio > max_artist_ratio + 1e-9:
        raise ValueError(f"Banc {bank_name} dépasse le plafond de répétition d'artiste ({worst_artist_ratio:.2%}).")
    if has_genres:
        non_afro = {
            g
            for a, b in selected
            for g in (a.genre, b.genre)
            if _is_non_afro_genre(g)
        }
        if len(non_afro) < 2:
            raise ValueError(
                f"Banc {bank_name} doit couvrir au moins 2 genres hors Afrobeats/Amapiano "
                f"(observé: {sorted(g for g in non_afro if g)})."
            )
    return selected


def split_disjoint_banks(
    tracks_or_pairs: Sequence[object],
    calibration_size: int = 20,
    validation_size: int = 30,
    max_pair_ratio: float = 0.20,
    max_artist_ratio: float = 0.20,
    seed: str = "mixflow-m2",
) -> DuelBankSplit:
    """Partitionne d'abord les morceaux par SHA-256 (0 commun) puis compose calibration et validation."""
    if not tracks_or_pairs:
        raise ValueError("tracks_or_pairs ne peut pas être vide.")

    parsed_pairs: list[tuple[BankTrack, BankTrack]] = []
    all_items_are_pairs = True
    unique_tracks: dict[str, BankTrack] = {}
    for item in tracks_or_pairs:
        pair_item = _extract_pair_item(item)
        if pair_item is None:
            all_items_are_pairs = False
            track = _normalize_track(item)
            unique_tracks.setdefault(track.track_id, track)
        else:
            parsed_pairs.append(pair_item)
            unique_tracks.setdefault(pair_item[0].track_id, pair_item[0])
            unique_tracks.setdefault(pair_item[1].track_id, pair_item[1])

    tracks_list = list(unique_tracks.values())
    has_genres = any(track.genre is not None for track in tracks_list)
    cal_tracks, val_tracks = _partition_tracks_sha256(
        tracks_list,
        calibration_size,
        validation_size,
        seed,
    )
    cal_ids = {t.track_id for t in cal_tracks}
    val_ids = {t.track_id for t in val_tracks}
    assert cal_ids.isdisjoint(val_ids)

    if all_items_are_pairs and parsed_pairs:
        cal_candidates = [(a, b) for a, b in parsed_pairs if a.track_id in cal_ids and b.track_id in cal_ids]
        val_candidates = [(a, b) for a, b in parsed_pairs if a.track_id in val_ids and b.track_id in val_ids]
    else:
        cal_candidates = [(a, b) for i, a in enumerate(cal_tracks) for j, b in enumerate(cal_tracks) if i != j]
        val_candidates = [(a, b) for i, a in enumerate(val_tracks) for j, b in enumerate(val_tracks) if i != j]

    cal_pairs = _select_bank_pairs(
        cal_candidates,
        calibration_size,
        max_pair_ratio,
        max_artist_ratio,
        has_genres,
        seed,
        "calibration",
    )
    val_pairs = _select_bank_pairs(
        val_candidates,
        validation_size,
        max_pair_ratio,
        max_artist_ratio,
        has_genres,
        seed,
        "validation",
    )

    used_cal_ids = {t.track_id for a, b in cal_pairs for t in (a, b)}
    used_val_ids = {t.track_id for a, b in val_pairs for t in (a, b)}
    shared_tracks = sorted(used_cal_ids & used_val_ids)
    if shared_tracks:
        raise AssertionError(f"Fuite de morceaux entre bancs: {shared_tracks}")

    cal_non_afro = sorted({g for a, b in cal_pairs for g in (a.genre, b.genre) if g and _is_non_afro_genre(g)})
    val_non_afro = sorted({g for a, b in val_pairs for g in (a.genre, b.genre) if g and _is_non_afro_genre(g)})

    return DuelBankSplit(
        calibration_tracks=tuple(sorted(cal_ids)),
        validation_tracks=tuple(sorted(val_ids)),
        calibration_pairs=tuple((a.to_dict(), b.to_dict()) for a, b in cal_pairs),
        validation_pairs=tuple((a.to_dict(), b.to_dict()) for a, b in val_pairs),
        metadata={
            "seed": seed,
            "calibration_size": len(cal_pairs),
            "validation_size": len(val_pairs),
            "max_pair_ratio": max_pair_ratio,
            "max_artist_ratio": max_artist_ratio,
            "shared_tracks_count": 0,
            "non_afro_genres_calibration": cal_non_afro,
            "non_afro_genres_validation": val_non_afro,
        },
    )
