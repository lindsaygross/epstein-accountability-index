"""
Build the static site.

The dashboard no longer needs a running server: this script asks the Flask app
for every response the front end uses, writes them out as JSON, and copies the
HTML, CSS and JS next to them. The result in ``site/`` can be hosted anywhere
that serves files (GitHub Pages, Netlify, an S3 bucket).

    python scripts/build_site.py            # writes ./site
    python -m http.server -d site 8000      # preview at http://localhost:8000

Only the light runtime dependencies are needed (flask, pandas, numpy, joblib).
"""

import argparse
import json
import re
import shutil
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.main import app  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
NETWORK_NODES = 90


def slugify(name: str, taken: set) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "person"
    slug, n = base, 2
    while slug in taken:
        slug, n = f"{base}-{n}", n + 1
    taken.add(slug)
    return slug


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def load_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def build(out: Path) -> None:
    client = app.test_client()
    get = lambda url: client.get(url).get_json()  # noqa: E731

    if out.exists():
        shutil.rmtree(out)
    (out / "data" / "person").mkdir(parents=True)

    # ── People ────────────────────────────────────────────────
    everyone = get("/api/people")
    shown = [p for p in everyone if p["status"] in ("scored", "context")]
    shown.sort(key=lambda p: (-p["impunity_index"], -p["evidence_index"], p["name"]))

    taken: set = set()
    slug_of = {p["name"]: slugify(p["name"], taken) for p in shown}
    sources = load_json(PROCESSED / "consequence_sources.json", {})

    portraits = load_json(PROCESSED / "portraits.json", {})
    portrait_dir = ROOT / "app" / "static" / "portraits"
    portraits = {n: v for n, v in portraits.items() if (portrait_dir / v["file"]).exists()}
    index_rows = []
    for p in shown:
        index_rows.append({
            "slug": slug_of[p["name"]],
            "name": p["name"],
            "status": p["status"],
            "role": p["role_label"],
            "bio": p["bio"],
            "sector": p["sector"],
            "country": p["country"] if p["country"] not in ("", "nan", "Unknown") else "",
            "ev": p["evidence_index"],
            "imp": p["impunity_index"] if p["status"] == "scored" else None,
            "level": p["level"] if p["status"] == "scored" else "",
            "tier": p["consequence_tier"],
            "flights": p["flights"],
            "bb": p["in_black_book"],
            "docs": p["doc_mentions"],
            "kw": p["keyword_cooccurrence"],
        })
        if p["name"] in portraits:
            index_rows[-1]["ph"] = portraits[p["name"]]["file"]

    # ── Per-person files ──────────────────────────────────────
    from urllib.parse import quote
    for p in shown:
        name = p["name"]
        detail = get(f"/api/person/{quote(name, safe='')}") or {}
        if detail.get("error"):
            continue
        cites = (get(f"/api/person/{quote(name, safe='')}/citations") or {}).get("citations", [])
        detail["slug"] = slug_of[name]
        detail["citations"] = cites
        detail["sources"] = sources.get(name, [])
        detail["connections"] = [
            {**c, "slug": slug_of.get(c["name"])} for c in detail.get("connections", [])
            if c["name"] in slug_of
        ]
        detail.pop("image_url", None)
        if name in portraits:
            detail["photo"] = {k: portraits[name][k] for k in ("credit", "license", "source")}
        detail.pop("badge", None)
        write_json(out / "data" / "person" / f"{slug_of[name]}.json", detail)

    # ── Network: the most-documented scored people and the links between them ──
    scored = [p for p in shown if p["status"] == "scored"]
    top = {p["name"] for p in sorted(scored, key=lambda p: -p["evidence_index"])[:NETWORK_NODES]}
    edges = [
        {"s": slug_of[e["source"]], "t": slug_of[e["target"]], "w": int(e["weight"])}
        for e in get("/api/edges")
        if e["source"] in top and e["target"] in top and e["source"] != e["target"]
    ]
    linked = {e["s"] for e in edges} | {e["t"] for e in edges}
    nodes = [slug_of[n] for n in top if slug_of[n] in linked]

    # ── Semantic map ──────────────────────────────────────────
    semantic = [
        {"slug": slug_of[pt["name"]], "x": pt["x"], "y": pt["y"]}
        for pt in (get("/api/semantic-space") or [])
        if isinstance(pt, dict) and pt.get("name") in slug_of
        and next(p for p in shown if p["name"] == pt["name"])["status"] == "scored"
    ]

    # ── Headline numbers ──────────────────────────────────────
    tiers = Counter(p["consequence_tier"] for p in scored)
    site_meta = load_json(PROCESSED / "site_meta.json", {})
    meta = {
        "built": date.today().isoformat(),
        "reviewed": site_meta.get("consequences_reviewed", ""),
        "documents": site_meta.get("documents_analyzed", 1413024),
        "registry": len(everyone),
        "scored": len(scored),
        "context": len(shown) - len(scored),
        "tier0": tiers.get(0, 0),
        "tier1": tiers.get(1, 0),
        "tier2": tiers.get(2, 0),
    }

    write_json(out / "data" / "index.json", {"meta": meta, "people": index_rows})
    write_json(out / "data" / "charts.json", {
        "network": {"nodes": nodes, "edges": edges},
        "semantic": semantic,
        "models": get("/api/model-results") or {},
        "ablation": get("/api/ablation-results") or [],
    })
    write_json(out / "data" / "photo-credits.json", [
        {"name": p["name"], **{k: portraits[p["name"]][k] for k in ("credit", "license", "source")}}
        for p in sorted(shown, key=lambda p: p["name"]) if p["name"] in portraits
    ])
    write_json(out / "data" / "timeline.json", load_json(PROCESSED / "case_timeline.json", {"items": []}))

    # ── Pages and assets ──────────────────────────────────────
    templates = ROOT / "app" / "templates"
    for page in ("index.html", "about.html"):
        shutil.copy(templates / page, out / page)
    shutil.copytree(ROOT / "app" / "static", out / "static",
                    ignore=shutil.ignore_patterns("images", ".DS_Store"))
    (out / ".nojekyll").write_text("")
    shutil.copy(out / "index.html", out / "404.html")

    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"Built {out} — {meta['scored']} scored, {meta['context']} context, "
          f"{len(edges)} links, {size:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "site"))
    build(Path(parser.parse_args().out))
