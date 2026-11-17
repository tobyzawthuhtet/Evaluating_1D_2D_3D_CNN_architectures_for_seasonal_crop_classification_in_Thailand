#!/usr/bin/env python
"""Static snapshot of the dashboard (Map, Predictions and Incremental tabs) for a Hugging Face static Space.

    python dashboard/export_static.py --out outputs/hf_space

Writes <out>/index.html (the dashboard page with only those three tabs, live progress removed, and a fetch shim
that maps the /api calls to the JSON files below), data/*.json (the API responses at export time), png/ (class
maps: original + crop-constrained, reference labels, partition outlines), surfaces/ (interactive response
surfaces of scripts/14_response_surface.py) and README.md (Space metadata). Nothing in the project is changed.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))
sys.path.insert(0, str(ROOT))

import app as dash                                        # noqa: E402  (the dashboard's Flask app)
from src.common.config import load_config                 # noqa: E402

KINDS = ("orig", "cons")                                   # class maps only; probability / margin maps are not exported
SURFACES = ROOT / "outputs/incremental_analysis/subset_25pct/figures"
DROP_TABS = ("pipeline", "splits", "training")


def get(c, url):
    r = c.get(url)
    if r.status_code != 200:
        raise RuntimeError(f"{url}: HTTP {r.status_code}")
    return r.get_json()


def sub(s: str, old: str, new: str, regex: bool = False) -> str:
    """Replace exactly one occurrence (fail loudly when the page changed)."""
    n = len(re.findall(old, s, re.S)) if regex else s.count(old)
    if n != 1:
        raise RuntimeError(f"page transform matched {n}x: {old[:80]!r}")
    if not regex:
        return s.replace(old, new)
    return re.sub(old, new if callable(new) else (lambda _: new), s, flags=re.S)


def hide(m) -> str:
    return f"<div hidden>{m.group(0)}</div>"


def page(default_inst: str, stamp: str) -> str:
    s = (ROOT / "dashboard/templates/index.html").read_text()
    s = sub(s, "<h1>Tha Chin seasonal crop pipeline</h1>",
            f'<h1>Tha Chin seasonal crop maps</h1>')
    s = sub(s, '<span id="updated"></span>', f'<span id="updated">snapshot {stamp}</span>')
    for t in DROP_TABS:                                    # sections stay (hidden): the page script references them
        s = sub(s, rf'\s*<button class="tab" data-view="{t}">[^<]*</button>', "", regex=True)
    # Map tab: no live pipeline progress in a snapshot
    s = sub(s, r'<label><input type="checkbox" data-layer="progress".*?</label>', hide, regex=True)
    s = sub(s, r'<h3>Live progress</h3>.*?<div id="tilesum" class="meta">[^<]*</div>', hide, regex=True)
    # Incremental tab: finished analysis - no ETA, processes, log; link the interactive surfaces
    s = sub(s, "<h2>Progress, current runs and grids</h2>", "<h2>Runs and validation grids</h2>")
    s = sub(s, "The surface fills in as runs finish (week 1 and the full season first). Test scores come later (stage 11).",
            'B-spline smoothed surfaces with validation and test scores: <a href="surfaces/surface3d_interactive_overall_accuracy.html" '
            'target="_blank">overall accuracy</a> · <a href="surfaces/surface3d_interactive_macro_f1.html" target="_blank">macro-F1</a>.')
    s = sub(s, "The 3D response surfaces: <code>python scripts/14_response_surface.py</code>",
            'Interactive surfaces (validation + test): <a href="surfaces/surface3d_interactive_overall_accuracy.html" target="_blank">OA</a> · '
            '<a href="surfaces/surface3d_interactive_macro_f1.html" target="_blank">macro-F1</a>')
    s = sub(s, r"\$\{alive\.length \? alive\.length \+ ' process'.*?: 'not running'\}", "complete", regex=True)
    s = sub(s, r'\s*<div class="meta">ETA \$\{x\.eta_hours.*?\n\s*· training samples', '\n      <div class="meta">training samples',
            regex=True)
    s = sub(s, r"\s*<span>ETA <b>\$\{x\.eta_hours.*?</b></span>", "", regex=True)
    s = sub(s, r" \+ `<h4>Log \(latest\)</h4>.*?\+ '</div>';", ";", regex=True)
    # PNGs are files next to the page
    s = sub(s, "const pngUrl = (site, name, t) => `/predictions/png/${P.inst}/${encodeURIComponent(site)}/${encodeURIComponent(name)}.png?t=${Math.round(t || 0)}`;",
            "const pngUrl = (site, name, t) => `png/${P.inst}/${encodeURIComponent(site)}/${encodeURIComponent(name)}.png`;")
    # only the class-map display options exist
    s = sub(s, r'<div class="rowc">\s*<label><input type="radio" name="pkind" value="pmax">.*?</div>', hide, regex=True)
    # no polling: the data does not change
    s = sub(s, r"async function refresh\(\) \{.*?setInterval\(loadStatic, 60000\);",
            "async function refresh() {}\n"
            "const savedTab = store.get('scc-tab', 'mapview');\n"
            "(document.querySelector(`.tab[data-view=\"${savedTab}\"]`) || document.querySelector('.tab')).click();\n"
            "loadStatic();", regex=True)
    shim = ("<script>\n// static snapshot: the dashboard's /api calls are served from files exported by dashboard/export_static.py\n"
            "(() => {\n  const real = window.fetch.bind(window);\n"
            "  const json = v => Promise.resolve(new Response(JSON.stringify(v), { headers: { 'Content-Type': 'application/json' } }));\n"
            "  window.fetch = (u, o) => {\n    if (typeof u !== 'string' || !u.startsWith('/api/')) return real(u, o);\n"
            "    const url = new URL(u, location.href), p = url.pathname, q = url.searchParams;\n"
            "    if (p.startsWith('/api/layers/')) return real(`data/layers/${p.split('/').pop()}.json`, o);\n"
            "    if (p === '/api/legend') return real('data/legend.json', o);\n"
            f"    if (p === '/api/predictions') return real(`data/predictions/${{q.get('instance') || '{default_inst}'}}.json`, o);\n"
            "    if (p === '/api/stage_detail/incremental') return real('data/incremental.json', o);\n"
            "    return json({});\n  };\n})();\n</script>\n")
    s = sub(s, "<script>\nconst PART_COLOR", shim + "<script>\nconst PART_COLOR")
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/hf_space")
    ap.add_argument("--title", default="Tha Chin seasonal crop maps")
    args = ap.parse_args()
    out = (ROOT / args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    (out / "data/layers").mkdir(parents=True)
    (out / "data/predictions").mkdir()
    cfg = load_config()
    insts = cfg["experiments"]["study"]["season_instances"]
    c = dash.app.test_client()
    w = lambda rel, v: (out / rel).write_text(json.dumps(v, separators=(",", ":")))

    for n in ("aoi", "blocks", "sample_regions"):
        w(f"data/layers/{n}.json", get(c, f"/api/layers/{n}"))
    w("data/legend.json", get(c, "/api/legend"))

    n_png, size = 0, 0
    for iid in insts:
        d = get(c, f"/api/predictions?instance={iid}")
        for st in d["sites"]:
            st["running"] = False
            src = dash.PRED_DIR / iid / st["name"]
            dst = out / "png" / iid / st["name"]
            names = [n for n in ("reference", "partition") if st.get(n)]
            for m in st["models"]:
                m["kinds"] = [k for k in m["kinds"] if k in KINDS]
                names += [f"{m['key']}__{k}" for k in m["kinds"]]
            dst.mkdir(parents=True, exist_ok=True)
            for n in names:
                shutil.copyfile(src / f"{n}.png", dst / f"{n}.png")
                n_png += 1
                size += (dst / f"{n}.png").stat().st_size
        w(f"data/predictions/{iid}.json", d)

    inc = get(c, "/api/stage_detail/incremental").get("inc") or {}
    keep = {k: inc[k] for k in ("done", "total", "settings", "progress", "grids") if k in inc}
    keep.update(current=[], recent=[], failed=[], eta_hours=None)
    w("data/incremental.json", {"inc": keep, "runs": [], "log": []})

    (out / "surfaces").mkdir()
    for f in sorted(SURFACES.glob("surface3d_interactive_*.html")):
        shutil.copyfile(f, out / "surfaces" / f.name)

    stamp = time.strftime("%d %b %Y")
    (out / "index.html").write_text(page(insts[0], stamp))
    (out / "README.md").write_text(
        f"---\ntitle: {args.title}\nemoji: 🌾\ncolorFrom: green\ncolorTo: blue\nsdk: static\napp_file: index.html\n"
        "pinned: false\n---\n\n"
        f"# {args.title}\n\nStatic snapshot ({stamp}) of the project dashboard for seasonal crop classification "
        "(Cassava, Corn, Paddy, Sugarcane) in the Tha Chin basin, Thailand, from Sentinel-2 indices and Sentinel-1 "
        "backscatter.\n\n"
        "* **Map** - area of interest, spatial train / validation / test blocks, inference sites.\n"
        "* **Predictions** - class maps of the four 15 km sites for six season instances (cool / hot / wet, 2022-2023): "
        "Experiment A models, and early- vs full-season maps of the incremental-analysis models, with held-out scores.\n"
        "* **Incremental** - validation accuracy over number of bands x number of weeks, with interactive response "
        "surfaces (validation and test).\n")
    print(f"{out}: {n_png} PNGs, {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
