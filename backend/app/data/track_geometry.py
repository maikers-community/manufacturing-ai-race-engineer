"""Build a track centre-line from OpenStreetMap.

Circuit de la Sarthe is OSM relation 2126739 ("Circuit des 24 Heures du Mans",
route=raceway, distance=13.626). Its member ways (role "") form the racing loop; a node with
role "start-finish" marks the timing line; ways with role "pit_lane" are the pit lane.

Usage (from backend/):
    uv run python -m app.data.track_geometry            # rebuilds app/tracks/le-mans.json

Map data © OpenStreetMap contributors, available under the Open Database License (ODbL).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import httpx

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
TRACKS_DIR = Path(__file__).resolve().parent.parent / "tracks"
ATTRIBUTION = "Map data © OpenStreetMap contributors (ODbL)"

TRACK_RELATIONS = {
    "le-mans": {
        "relation": 2126739,
        # a point shortly after the line in race direction (Dunlop curve) to orient the loop
        "direction_hint": (47.9545, 0.2085),
    }
}

Point = tuple[float, float]  # (lat, lon)


def _key(p: Point) -> tuple[float, float]:
    return (round(p[0], 7), round(p[1], 7))


def project(points: list[Point], lat0: float, lon0: float) -> list[tuple[float, float]]:
    """Equirectangular projection to metres (x east, y north). Fine at circuit scale."""
    k = 111_320.0
    c = math.cos(math.radians(lat0))
    return [((lon - lon0) * k * c, (lat - lat0) * k) for lat, lon in points]


def polyline_length(xy: list[tuple[float, float]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(xy, xy[1:], strict=False))


def chain_ways(ways: list[list[Point]]) -> list[Point]:
    """Join ways sharing end nodes into one closed loop (ways may be reversed / unordered)."""
    remaining = [list(w) for w in ways if len(w) >= 2]
    if not remaining:
        raise ValueError("no ways")
    loop = remaining.pop(0)

    def attach(loop: list[Point], w: list[Point]) -> list[Point] | None:
        if _key(w[0]) == _key(loop[-1]):
            return loop + w[1:]
        if _key(w[-1]) == _key(loop[-1]):
            return loop + list(reversed(w))[1:]
        if _key(w[-1]) == _key(loop[0]):
            return w[:-1] + loop
        if _key(w[0]) == _key(loop[0]):
            return list(reversed(w))[:-1] + loop
        return None

    while remaining:
        for idx, w in enumerate(remaining):
            joined = attach(loop, w)
            if joined is not None:
                loop = joined
                del remaining[idx]
                break
        else:
            raise ValueError(f"{len(remaining)} way(s) could not be connected to the loop")
    if _key(loop[0]) != _key(loop[-1]):
        raise ValueError("ways do not form a closed loop")
    return loop


def orient_loop(loop: list[Point], start: Point, direction_hint: Point) -> list[Point]:
    """Rotate the closed loop to begin at `start` and run in race direction."""
    pts = loop[:-1]
    i0 = min(range(len(pts)), key=lambda i: math.dist(pts[i], start))
    pts = pts[i0:] + pts[:i0]
    hint = min(range(len(pts)), key=lambda i: math.dist(pts[i], direction_hint))
    if hint > len(pts) / 2:  # hint is "behind" us -> reverse
        pts = [pts[0]] + list(reversed(pts[1:]))
    if math.dist(pts[0], start) > 1e-9:
        pts = [start] + pts
    return pts + [pts[0]]


def build_from_relation(rel: dict, direction_hint: Point) -> dict:
    members = rel["members"]
    loop_ways = [
        [(g["lat"], g["lon"]) for g in m["geometry"]]
        for m in members
        if m["type"] == "way" and m.get("role", "") == ""
    ]
    pit_ways = [
        [(g["lat"], g["lon"]) for g in m["geometry"]]
        for m in members
        if m["type"] == "way" and m.get("role") == "pit_lane"
    ]
    sf = [m for m in members if m["type"] == "node" and m.get("role") == "start-finish"]
    named = [
        (m.get("tags", {}).get("name") or "", m["geometry"][len(m["geometry"]) // 2])
        for m in members
        if m["type"] == "way" and m.get("role", "") == ""
    ]
    loop = chain_ways(loop_ways)
    start = (sf[0]["lat"], sf[0]["lon"]) if sf else loop[0]
    loop = orient_loop(loop, start, direction_hint)

    lat0 = sum(p[0] for p in loop) / len(loop)
    lon0 = sum(p[1] for p in loop) / len(loop)
    xy = project(loop, lat0, lon0)
    pit_xy = [project(w, lat0, lon0) for w in pit_ways]
    cum = [0.0]
    for a, b in zip(xy, xy[1:], strict=False):
        cum.append(cum[-1] + math.dist(a, b))
    labels: dict[str, float] = {}
    for name, mid in named:
        if not name or name in labels:
            continue
        i = min(range(len(loop)), key=lambda k: math.dist(loop[k], (mid["lat"], mid["lon"])))
        labels[name] = round(cum[i], 1)
    return {
        "source": f"OpenStreetMap relation {rel['id']}",
        "attribution": ATTRIBUTION,
        "origin": {"lat": lat0, "lon": lon0},
        "osm_length_m": round(polyline_length(xy), 1),
        "centerline": [[round(x, 2), round(y, 2)] for x, y in xy],
        "pit_lane": [[[round(x, 2), round(y, 2)] for x, y in w] for w in pit_xy],
        "labels": [{"name": n, "dist_m": d} for n, d in sorted(labels.items(), key=lambda x: x[1])],
    }


def fetch_relation(relation_id: int, client: httpx.Client | None = None) -> dict:
    query = f"[out:json][timeout:60];relation({relation_id});out geom;way(r);out tags;"
    own = client is None
    client = client or httpx.Client(timeout=120, headers={"User-Agent": "paddock-pulse/0.1"})
    last_exc: Exception | None = None
    elements = None
    try:
        for attempt in range(3):
            for url in OVERPASS_URLS:
                try:
                    resp = client.post(url, data={"data": query})
                    resp.raise_for_status()
                    elements = resp.json()["elements"]
                    break
                except (httpx.HTTPError, ValueError, KeyError) as exc:
                    last_exc = exc
                    print(f"  {url} failed ({exc}); retrying", file=sys.stderr)
            if elements is not None:
                break
            time.sleep(2 * (attempt + 1))
    finally:
        if own:
            client.close()
    if elements is None:
        raise RuntimeError(f"Overpass unavailable: {last_exc}")
    rels = [e for e in elements if e["type"] == "relation"]
    if not rels:
        raise RuntimeError(f"relation {relation_id} not found")
    rel = rels[0]
    names = {e["id"]: e.get("tags", {}) for e in elements if e["type"] == "way"}
    for m in rel["members"]:
        if m["type"] == "way" and m["ref"] in names:
            m["tags"] = names[m["ref"]]
    return rel


def main(argv: list[str] | None = None) -> int:
    track_id = (argv or sys.argv[1:] or ["le-mans"])[0]
    cfg = TRACK_RELATIONS[track_id]
    data = None
    for attempt in range(3):
        rel = fetch_relation(cfg["relation"])
        try:
            data = build_from_relation(rel, cfg["direction_hint"])
            break
        except ValueError as exc:  # incomplete response from an overloaded server
            print(f"  incomplete geometry ({exc}); retrying", file=sys.stderr)
            time.sleep(3 * (attempt + 1))
    if data is None:
        raise RuntimeError("could not build a closed loop from OSM data")
    TRACKS_DIR.mkdir(exist_ok=True)
    out = TRACKS_DIR / f"{track_id}.json"
    out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"saved {out} - {len(data['centerline'])} points, {data['osm_length_m']} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
