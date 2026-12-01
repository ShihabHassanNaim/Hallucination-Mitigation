"""Tests for the static site build.

The static build is what gets published to a static host, so a drift
between the generator and the site it produces has to fail here rather
than in the browser. The two things worth checking are that every file the
front-end fetches exists, and that the site reports the truth about what
it can and cannot do: the live pipeline is not part of a static build, and
the site must say so rather than implying a working query box.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "vercel_site"


def _build(tmp_path: Path) -> Path:
    """Build the static site into a temporary directory."""
    from scripts import build_static_site as bss

    out = tmp_path / "site"
    import sys

    argv = sys.argv
    sys.argv = ["build_static_site", "--out", str(out)]
    try:
        bss.main()
    finally:
        sys.argv = argv
    return out


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """A freshly built static site."""
    return _build(tmp_path_factory.mktemp("static"))


def test_the_build_produces_every_page(site):
    """Each page of the demo site must exist as a static file."""
    for name in ("index.html", "evaluation.html", "structure.html",
                 "literature.html"):
        path = site / name
        assert path.exists(), f"{name} is missing from the static build"
        assert path.stat().st_size > 0, f"{name} is empty"


def test_every_file_the_javascript_fetches_exists(site):
    """A fetch() of a file that is not published is a broken page."""
    referenced: set[str] = set()
    for js in (site / "static" / "js").glob("*.js"):
        referenced.update(re.findall(r'"data/([a-z_]+\.json)"', js.read_text(encoding="utf-8")))

    assert referenced, "no data files are referenced — the rewrite did not run"
    # The per-dataset files are named at runtime from the slug the user
    # picks, so the literal in the source is a template, not a filename.
    # Their existence is checked by the dataset-selector test below.
    referenced = {name for name in referenced if not name.endswith("__slug.json")}
    missing = [
        name for name in sorted(referenced)
        if not (site / "data" / name).exists()
    ]
    assert not missing, f"the site fetches files that are not published: {missing}"


def test_no_javascript_still_calls_a_server_endpoint(site):
    """Every /api/ fetch must have been rewritten to a static file.

    A leftover fetch("/api/...") would 404 on a static host and leave the
    page half-rendered.
    """
    leftovers = []
    for js in (site / "static" / "js").glob("*.js"):
        text = js.read_text(encoding="utf-8")
        for match in re.finditer(r'(?:fetch|fetchJSON)\(\s*["\'`](/api/[^"\'`]*)', text):
            leftovers.append(f"{js.name}: {match.group(1)}")

    assert not leftovers, (
        "these calls would 404 on a static host: " + "; ".join(leftovers)
    )


def test_the_rewritten_javascript_is_still_valid(site):
    """A rewrite that breaks the syntax would leave a blank page.

    The rewrite edits the front-end's own source, so it has to be checked
    the way a browser would: parsed, not merely grepped.
    """
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("node is not available to parse the rewritten JavaScript")

    for js in sorted((site / "static" / "js").glob("*.js")):
        result = subprocess.run(
            [node, "--check", str(js)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, (
            f"{js.name} is not valid JavaScript after the rewrite:\n"
            f"{result.stderr}"
        )


def test_the_dataset_selector_points_at_files_that_exist(site):
    """Each dataset's payload must be published under the name the JS uses.

    The front-end builds ``evaluation__<slug>.json`` at runtime from the
    slug the user picks, so a dataset in the registry whose payload was
    not written would 404 the moment that pill is clicked.
    """
    from src.evaluation.report import DATASET_REGISTRY

    data_dir = site / "data"
    for slug in DATASET_REGISTRY:
        for stem in ("evaluation", "accuracy"):
            path = data_dir / f"{stem}__{slug}.json"
            assert path.exists(), (
                f"{path.name} is missing; selecting the {slug} dataset in the "
                f"UI would 404"
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            assert payload, f"{path.name} is empty"


def test_the_dataset_selector_interpolates_the_slug_at_runtime(site):
    """The slug must be interpolated, not baked into the file name.

    The rewritten builder has to produce a template literal — a plain
    string would ask for a file literally named ``evaluation__slug.json``,
    which does not exist, and the dataset selector would silently stop
    working while every other test still passed.
    """
    app_js = (site / "static" / "js" / "app.js").read_text(encoding="utf-8")

    # Find the URL builder and the template literal it produces.
    builders = re.findall(
        r'data/(\w+)__\$\{(\w+)\}\.json', app_js
    )
    assert builders, (
        "the dataset URL builder does not interpolate the slug; it would "
        "fetch a file literally named after the variable"
    )
    for stem, variable in builders:
        # Every dataset in the registry must have a published payload
        # under the name the interpolation produces.
        from src.evaluation.report import DATASET_REGISTRY

        for slug in DATASET_REGISTRY:
            target = site / "data" / f"{stem}__{slug}.json"
            assert target.exists(), (
                f"the builder would fetch {target.name}, which is not published"
            )

    # And no literal "…__slug.json" may survive, which is the failure
    # this test exists to catch.
    assert "data/evaluation__slug.json" not in app_js, (
        "the built JavaScript still asks for a file literally named "
        "'evaluation__slug.json'"
    )


def test_the_published_numbers_are_the_real_measurements(site):
    """The static site must carry the measured artefacts, not projections."""
    payload = json.loads((site / "data" / "evaluation.json").read_text(encoding="utf-8"))
    aggregate = payload.get("aggregate", {})
    assert aggregate.get("detection_roc_auc", 0) > 0.5, (
        "the published evaluation carries no real detection score"
    )
    assert aggregate.get("n_queries", 0) > 0, "the published evaluation is empty"


def test_the_site_says_it_is_not_live(site):
    """A static host cannot run the pipeline, and the site must admit it.

    Reporting "live" would be a false claim: the models are not loaded and
    the query box would fail.
    """
    health = json.loads((site / "data" / "health.json").read_text(encoding="utf-8"))
    assert health.get("status") == "static"
    assert health.get("index_loaded") is False

    status = json.loads((site / "data" / "models_status.json").read_text(encoding="utf-8"))
    assert status.get("mode") != "live", (
        "the static build must not claim a live pipeline"
    )
    assert all(not c.get("active") for c in status.get("components", [])), (
        "no component can be active in a static build"
    )


def test_the_build_is_small_enough_for_a_static_host(site):
    """The bundle must stay far below a static host's limits.

    A static host is cheap and generous with a few megabytes of files; the
    point of this limit is that the build must never start bundling model
    weights, which would make it both enormous and useless.
    """
    total = sum(f.stat().st_size for f in site.rglob("*") if f.is_file())
    assert total < 20 * 1024 * 1024, (
        f"the static build is {total/1024/1024:.1f} MB, which suggests model "
        f"weights or datasets have leaked into it"
    )
    for path in site.rglob("*"):
        if path.is_file():
            assert path.suffix not in {".safetensors", ".bin", ".pt", ".onnx"}, (
                f"{path} looks like a model weight and must not be published"
            )


def test_the_bundle_is_deployable_without_a_server_function(site):
    """Vercel must be able to serve this as pure static files.

    The whole reason the static build exists is that the pipeline cannot
    run on a serverless host: torch alone exceeds the Python bundle limit
    and there is no GPU. If the build ever grew a function, it would stop
    being deployable for exactly the reason it was created.
    """
    assert not (site / "api").exists(), (
        "the static build must not contain an API function — the pipeline "
        "cannot run on a serverless host"
    )
    for path in site.rglob("*"):
        if path.is_file():
            assert path.suffix not in {".py", ".pyc"}, (
                f"{path} is Python source; the bundle must be static files only"
            )


def test_the_vercel_config_is_written(site):
    """The clean-URL rules are what let /evaluation serve the page."""
    config_path = site / "vercel.json"
    assert config_path.exists(), "vercel.json is missing from the build"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config.get("cleanUrls") is True, (
        "without cleanUrls, /evaluation would 404 on the host"
    )


def test_the_pages_reference_the_rewritten_assets(site):
    """The pages must point at relative paths that exist in the bundle.

    A template that still emits ``/static/app.js`` would break the site
    when it is served from a subdirectory, and one that emits a missing
    file would break it everywhere.
    """
    for name in ("index.html", "evaluation.html", "structure.html",
                 "literature.html"):
        html = (site / name).read_text(encoding="utf-8")
        assert "/static/" not in html, (
            f"{name} still references an absolute /static/ path"
        )
        for ref in re.findall(r'(?:href|src)="([^"]+)"', html):
            if ref.startswith(("http://", "https://", "#", "mailto:")):
                continue
            # A root-absolute path is resolved by the host: Vercel's
            # cleanUrls serves /structure from structure.html. A
            # relative path is resolved against the page's own directory.
            if ref.startswith("/"):
                target = site / ref.lstrip("/")
            else:
                target = (site / name).parent / ref
            if target.is_dir() or ref == "/":
                # The root route is served by index.html.
                target = target / "index.html" if target.is_dir() else site / "index.html"
            elif target.suffix == "":
                # An extensionless route is served by the clean-URL rule.
                target = target.with_suffix(".html")
            assert target.exists(), f"{name} references a missing file: {ref}"


def test_the_live_query_box_explains_itself(site):
    """The disabled query must say why, not just fail.

    The static host has no GPU and no checkpoints. A query box that
    silently does nothing reads as a broken site; one that says why reads
    as an honest one.
    """
    app_js = (site / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert "staticNotice" in app_js, (
        "the static build must explain why the live query is unavailable"
    )
    assert "not part of" in app_js.lower(), (
        "the explanation must say the pipeline is not in the static build"
    )
    for path in site.rglob("*"):
        if path.is_file():
            assert path.suffix not in {".safetensors", ".bin", ".pt", ".onnx"}, (
                f"{path} looks like a model weight and must not be published"
            )
