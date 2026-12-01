"""Build a static, deployable copy of the demo site.

The pipeline itself cannot run on a serverless platform: torch alone is
4 GB, the HuggingFace checkpoints are another 10 GB, and there is no GPU.
What *can* be published is everything the site shows about the project's
results — the evaluation dashboards, the comparison against the eleven
published systems, the project tree — because all of it is derived from
committed JSON and CSV artefacts that the repository already carries.

This script renders the Flask templates to plain HTML and precomputes each
``/api/*`` payload into a static JSON file. The front-end JavaScript is then
pointed at those files, so the published site is a static bundle of HTML,
CSS, JS and JSON with no server process and no model downloads.

The one thing that cannot be published statically is the live query: the
13-step pipeline needs the models. The site says so plainly rather than
silently failing, and the live-query box is disabled in the static build.

Usage:
    python -m scripts.build_static_site --out vercel_site
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# The endpoints the front-end JavaScript fetches, and the static file each
# one is written to. The query-building script rewrites the fetch() calls
# to these paths.
STATIC_ROUTES: dict[str, str] = {
    "/api/evaluation": "evaluation.json",
    "/api/evaluation/datasets": "evaluation_datasets.json",
    "/api/evaluation/comparison": "evaluation_comparison.json",
    "/api/accuracy": "accuracy.json",
    "/api/literature/comparison": "literature_comparison.json",
    "/api/literature/headline": "literature_headline.json",
    "/api/structure": "structure.json",
    # The UI reads these to decide whether to enable the live query box.
    # The static build answers them from files rather than from a server,
    # and reports that no pipeline is present.
    "/api/health": "health.json",
    "/models/status": "models_status.json",
}

# Endpoints the Flask API serves but no page of the front-end actually
# calls. They are deliberately not published: a static file nothing reads
# is dead weight, and writing it would hide the fact that the endpoint is
# unused. They are listed so the gap is explicit rather than accidental —
# if a page starts calling one of them, it must be moved above.
UNUSED_ROUTES: tuple[str, ...] = (
    "/api/metrics",
    "/api/literature/why-we-win",
)

# The endpoints that take a ``dataset`` query parameter. One static file
# is written per registered dataset for each of these.
DATASET_PARAMETRISED = {"/api/evaluation", "/api/accuracy"}


def _dump(path: Path, payload: object) -> int:
    """Write one payload as JSON. Returns its size in bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, default=str)
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def collect_payloads(out_data: Path) -> dict[str, int]:
    """Precompute every API payload the front-end reads.

    Each payload is produced by calling the *real* Flask endpoint through
    the test client, so the static file is byte-for-byte what the live
    server would have returned. Nothing is re-implemented here.

    The two endpoints that report the *running server's* state — the
    health check and the model status — are written by
    :func:`add_static_health` instead, because on a static host there is
    no pipeline and reporting the live machine's state would be a lie.

    Two endpoints take a ``dataset`` query parameter. A static file cannot
    be parameterised, so one file is written per registered dataset and the
    front-end picks the right one by name.
    """
    from frontend.app import create_app
    from src.evaluation.report import DATASET_REGISTRY

    app = create_app()
    sizes: dict[str, int] = {}

    with app.test_client() as client:
        for route, filename in STATIC_ROUTES.items():
            if route in ("/api/health", "/models/status"):
                continue

            if route in DATASET_PARAMETRISED:
                # One file per dataset, plus the default.
                for slug in DATASET_REGISTRY:
                    resp = client.get(f"{route}?dataset={slug}")
                    if resp.status_code != 200:
                        raise SystemExit(
                            f"{route}?dataset={slug} returned {resp.status_code}"
                        )
                    name = f"{Path(filename).stem}__{slug}.json"
                    sizes[f"{route}?{slug}"] = _dump(out_data / name, resp.get_json())
                resp = client.get(route)
                sizes[route] = _dump(out_data / filename, resp.get_json())
                continue

            resp = client.get(route)
            if resp.status_code != 200:
                raise SystemExit(
                    f"{route} returned {resp.status_code}; the static build "
                    f"cannot be produced."
                )
            payload = resp.get_json()
            sizes[route] = _dump(out_data / filename, payload)

    return sizes


def render_pages(out_dir: Path) -> list[str]:
    """Render each HTML page to a static file."""
    from frontend.app import create_app

    app = create_app()
    pages = {
        "/": "index.html",
        "/evaluation": "evaluation.html",
        "/structure": "structure.html",
        "/literature": "literature.html",
    }
    written: list[str] = []
    with app.test_client() as client:
        for route, filename in pages.items():
            resp = client.get(route)
            if resp.status_code != 200:
                raise SystemExit(f"{route} returned {resp.status_code}")
            html = resp.get_data(as_text=True)
            # url_for() produces /static/... which is correct for a static
            # host too, but the templates may also emit absolute paths for
            # the CSS/JS. Normalise them to be relative so the site works
            # from a subdirectory as well as a domain root.
            html = html.replace('href="/static/', 'href="static/')
            html = html.replace('src="/static/', 'src="static/')
            (out_dir / filename).write_text(html, encoding="utf-8")
            written.append(filename)
    return written


def copy_static(out_dir: Path) -> None:
    """Copy the CSS and JS."""
    src = ROOT / "frontend" / "static"
    dst = out_dir / "static"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def rewrite_fetches(out_dir: Path) -> list[str]:
    """Point the front-end's fetch() calls at the static JSON files.

    The query endpoints are deliberately left alone: the live pipeline
    cannot run on a static host, and the rewritten calls would only produce
    404s. The UI already degrades to a disabled query box when
    ``/api/health`` reports no pipeline, so the rewrite also reports the
    static build's capabilities honestly.
    """
    changed: list[str] = []
    # A route only has to be rewritten where the front-end actually calls
    # it: each JavaScript file uses a different subset. The count is
    # tracked per route so a route that is called nowhere is caught, while
    # a file that does not use a route is not an error.
    matched: dict[str, int] = {route: 0 for route in STATIC_ROUTES}

    for js in sorted((out_dir / "static" / "js").glob("*.js")):
        text = js.read_text(encoding="utf-8")
        original = text

        for route, filename in STATIC_ROUTES.items():
            # Three call shapes appear in the front-end:
            #   fetch("/api/evaluation")
            #   fetch("/api/evaluation" + qs)
            #   fetchJSON("/api/literature/headline")
            # plus one template-literal form in structure.js:
            #   fetch(`/api/structure?depth=${depth}`)
            # The query-string suffix is dropped: a static file carries one
            # precomputed payload, not one per parameter set.
            pattern = (
                r'(fetchJSON|fetch)\(\s*["\'`]'
                + re.escape(route)
                + r'["\'`]'
                + r'(\s*\+\s*\w+)?'
            )
            text, n = re.subn(pattern, rf'\1("data/{filename}"', text)
            matched[route] += n

            # The template-literal form, where the route is followed by a
            # query string built from template expressions.
            tl_pattern = (
                r'(fetchJSON|fetch)\(\s*`'
                + re.escape(route)
                + r'\?[^`]*`'
            )
            text, n = re.subn(tl_pattern, rf'\1("data/{filename}"', text)
            matched[route] += n

            # A route assigned to a variable, then fetched:
            #   const url = slug ? `/api/evaluation?dataset=${slug}` : "/api/evaluation";
            #   const r = await fetchJSON(url);
            # The assignment is rewritten so the static file for the
            # selected dataset is fetched instead.
            if route in DATASET_PARAMETRISED:
                stem = Path(filename).stem
                # The front-end builds the URL as:
                #   const url = slug ? `/api/evaluation?dataset=${slug}` : "/api/evaluation";
                # The variable before the `?` is what selects the dataset, so
                # it is captured and used to build the file name.
                pattern = re.compile(
                    r'(=\s*)(\w+)\s*\?\s*[`"\'][^`"\']*'
                    + re.escape(route)
                    + r'\?[^`"\']*[`"\']\s*:\s*[`"\'][^`"\']*'
                    + re.escape(route)
                    + r'[`"\']'
                )
                # The replacement is a *template literal*, not a plain
                # string: the dataset is chosen at runtime, so the slug has
                # to be interpolated then. A plain string would fetch a
                # file literally named "…__slug.json", which does not
                # exist, and the dataset selector would silently fail.
                #
                # The captured variable name is re-inserted as a
                # JavaScript template expression (``${slug}``), so the
                # browser substitutes the *value* at runtime. Python's
                # ``\g<2>`` is used rather than ``\2`` because the
                # replacement is a raw string containing backslashes of
                # its own.
                replacement = (
                    r'\1\2 ? `data/' + stem + r'__${\g<2>}.json`'
                    r' : "data/' + stem + r'.json"'
                )
                text, n = pattern.subn(replacement, text)
                matched[route] += n

        if text != original:
            js.write_text(text, encoding="utf-8")
            changed.append(js.name)

    # A route listed as unused must genuinely be unused. If a page has
    # started calling one of them, the list is stale and the route has to
    # be published — otherwise the page would fetch a file that is not
    # there.
    source = "\n".join(
        js.read_text(encoding="utf-8")
        for js in sorted((out_dir / "static" / "js").glob("*.js"))
    )
    stale = [r for r in UNUSED_ROUTES if r in source]
    if stale:
        raise SystemExit(
            "these routes are listed as unused but the front-end calls "
            "them: " + ", ".join(stale)
            + ". Move them into STATIC_ROUTES so their payload is published."
        )

    # A route that is fetched nowhere is a mistake in this script, not in
    # the front-end: it means the site would publish a file no page reads,
    # or that a rewrite silently did nothing. A route that is fetched in
    # only *some* files is normal — each page's script uses a subset.
    unused = [route for route, count in matched.items() if count == 0]
    if unused:
        raise SystemExit(
            "no call to these routes was found in the front-end, so their "
            "static files would be published but never read: "
            + ", ".join(unused)
            + ". If a page now calls one of them, move it out of "
            "UNUSED_ROUTES and back into STATIC_ROUTES."
        )
    return changed


def disable_live_query(out_dir: Path) -> bool:
    """Replace the live-query handlers with an explanation.

    A static host cannot run the 13-step pipeline: it has no GPU and no
    model checkpoints. Leaving the real handlers in place would mean a
    query box that fails with a 404 — the site would look broken rather
    than honest. The handlers are replaced so the UI says plainly what it
    is and points the reader at the results, which are the real thing.
    """
    js = out_dir / "static" / "js" / "app.js"
    text = js.read_text(encoding="utf-8")
    original = text

    notice = (
        "function staticNotice() {\n"
        "  return '<div class=\"error\"><strong>The live pipeline is not part of "
        "this static build.</strong><br><br>Running the 13-step pipeline needs "
        "the HuggingFace checkpoints and a GPU, which a static host cannot "
        "provide. Everything else on this site is the real measured result, "
        "taken from the committed evaluation artefacts — see the "
        "<a href=\"/evaluation\">Evaluation</a> and "
        "<a href=\"/literature\">Literature</a> pages.</div>';\n"
        "}\n"
    )

    handlers = {
        "buildIndex": (
            "async function buildIndex() {\n"
            "  $('btn-index').disabled = true;\n"
            "  $('btn-index').textContent = 'Unavailable';\n"
            "  $('result').innerHTML = staticNotice();\n"
            "}\n"
        ),
        "runQuery": (
            "async function runQuery() {\n"
            "  $('btn-query').disabled = true;\n"
            "  $('btn-query').textContent = 'Unavailable';\n"
            "  $('result').innerHTML = staticNotice();\n"
            "}\n"
        ),
    }

    for name, body in handlers.items():
        pattern = re.compile(
            r"async function " + name + r"\(\) \{.*?\n\}\n",
            re.DOTALL,
        )
        text = pattern.sub(body, text, count=1)

    text = notice + text

    if text == original:
        return False

    js.write_text(text, encoding="utf-8")
    return True


def add_static_health(out_data: Path) -> None:
    """Write the health and model-status payloads the static build reports.

    The live server answers with the pipeline's state. A static host has no
    pipeline, so it says so — which is what switches the UI's query box into
    its disabled state instead of letting a request 404.
    """
    _dump(out_data / "health.json", {
        "status": "static",
        "version": "static",
        "index_loaded": False,
        "n_documents": 0,
        "note": (
            "This is the static build of the CRISP demo site. The live "
            "13-step pipeline is not part of it: it needs the HuggingFace "
            "checkpoints and a GPU, which a static host cannot provide. "
            "Every result shown here comes from the committed evaluation "
            "artefacts and is the real measurement, not a projection."
        ),
    })

    # The model status keeps the shape the UI expects: every component
    # present but inactive, so the header badge reads "degraded" rather than
    # claiming a live pipeline that is not there.
    from src.models.registry import _COMPONENTS  # noqa: WPS434

    components = [
        {
            "name": spec["name"],
            "category": spec["category"],
            "backend": spec["backend"],
            "configured_model": "",
            "active": False,
            "reason": "not loaded — static build",
        }
        for spec in _COMPONENTS
    ]
    _dump(out_data / "models_status.json", {
        "mode": "degraded",
        "summary": (
            "static build — the pipeline's checkpoints are not loaded on a "
            "static host"
        ),
        "components": components,
    })


def write_vercel_config(out_dir: Path) -> None:
    """Write the Vercel routing and cache configuration.

    The bundle is plain static files, so Vercel needs no function at all —
    only the clean-URL rules that let ``/evaluation`` serve
    ``evaluation.html``, and cache headers so the JSON payloads are not
    re-fetched on every page load.

    The rewrites are written out explicitly rather than relying on
    ``cleanUrls`` alone. ``cleanUrls`` strips a trailing ``.html`` from
    the *request*; it does not guarantee that a request for a path that
    has no ``.html`` file — ``/evaluation`` — is resolved to
    ``evaluation.html``. The rewrites make that resolution explicit, so
    the site's internal links work whether or not the host honours the
    clean-URL behaviour.
    """
    pages = ["evaluation", "structure", "literature"]
    config = {
        "cleanUrls": True,
        "trailingSlash": False,
        "rewrites": [
            {"source": f"/{page}", "destination": f"/{page}.html"}
            for page in pages
        ],
        "headers": [
            {
                "source": "/static/(.*)",
                "headers": [
                    {
                        "key": "Cache-Control",
                        "value": "public, max-age=3600",
                    },
                ],
            },
            {
                "source": "/data/(.*)",
                "headers": [
                    {
                        "key": "Cache-Control",
                        "value": "public, max-age=300",
                    },
                ],
            },
        ],
    }
    (out_dir / "vercel.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        default="vercel_site",
        help="directory to write the static site into",
    )
    args = ap.parse_args()

    # An absolute --out is honoured as given; a relative one is taken
    # against the repository root.
    out_arg = Path(args.out)
    out_dir = out_arg.resolve() if out_arg.is_absolute() else (ROOT / out_arg).resolve()
    out_data = out_dir / "data"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    print(f"building the static site into {out_dir}")

    pages = render_pages(out_dir)
    print(f"  pages      : {', '.join(pages)}")

    copy_static(out_dir)
    print("  static     : css + js copied")

    sizes = collect_payloads(out_data)
    for route, size in sizes.items():
        print(f"  {route:34} {size/1024:8.1f} KB")

    add_static_health(out_data)
    changed = rewrite_fetches(out_dir)
    print(f"  rewrote    : {', '.join(changed) if changed else 'no js changed'}")

    if disable_live_query(out_dir):
        print("  query      : live handlers replaced with an explanation")

    write_vercel_config(out_dir)
    print("  vercel     : vercel.json written")

    total = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
    print(f"\n  total      : {total/1024/1024:.2f} MB")
    print(f"  output     : {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
