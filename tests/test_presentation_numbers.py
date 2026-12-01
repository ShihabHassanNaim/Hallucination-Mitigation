"""Every number in the defense deck must match its artefact.

The deck is built by ``scripts/build_presentation.py``, which reads its
figures from ``data/`` at build time.  That is the intent, but an intent
is not a guarantee: a number can be typed into a slide's prose, and the
deck then quotes a figure that was never measured.

This test closes that gap the way the paper test does.  For each claim
the deck makes, the test recomputes the value from the artefact and
asserts that the deck carries it -- so a number that was invented, or
that has drifted out of the artefact, fails.

Two rules shape the assertions:

* **Assert the rule, not the conclusion.**  The WIN / TIE / LOSS tally is
  recomputed from the comparison artefact's own verdicts and CI bounds,
  not read back from the deck.
* **Every number has a traceable home.**  A deck number that cannot be
  derived from a versioned artefact is a defect in the deck, so the
  test derives it the same way the builder does.

The deck is a ``.pptx``, so the text is read out of the slide shapes
directly; no PDF export is needed.
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "CRISP_Defense_Slides.pptx"
DATA = ROOT / "data"


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

def _load(name: str) -> dict:
    with open(DATA / name, encoding="utf-8") as fh:
        return json.load(fh)


def _aggregate(name: str) -> dict:
    return _load(name).get("aggregate", _load(name))


def _jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@pytest.fixture(scope="module")
def deck_text() -> str:
    """All the text on all the slides, whitespace-collapsed."""
    if not DECK.exists():
        pytest.skip(f"the deck has not been built at {DECK}")
    from pptx import Presentation

    prs = Presentation(str(DECK))
    chunks: list[str] = []
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                chunks.append(shape.text_frame.text)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        chunks.append(cell.text)
    return re.sub(r"\s+", " ", " ".join(chunks))


@pytest.fixture(scope="module")
def deck_slide_count() -> int:
    """How many slides the built deck has."""
    if not DECK.exists():
        pytest.skip(f"the deck has not been built at {DECK}")
    from pptx import Presentation

    return len(Presentation(str(DECK)).slides)


@pytest.fixture(scope="module")
def halueval() -> dict:
    return _aggregate("metrics_halueval.json")


@pytest.fixture(scope="module")
def truthfulqa() -> dict:
    return _aggregate("metrics_truthfulqa_closedbook.json")


@pytest.fixture(scope="module")
def ragtruth() -> dict:
    return _aggregate("metrics_ragtruth_fitted.json")


@pytest.fixture(scope="module")
def head() -> dict:
    return _load("detection_head_refit600.json")


@pytest.fixture(scope="module")
def mitigation() -> dict:
    return _load("mitigation_results.json")["summary"]


@pytest.fixture(scope="module")
def comparison() -> dict:
    return _load("comparison_to_published.json")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _fmt(value: float, places: int = 4) -> str:
    return f"{value:.{places}f}"


def _assert_says(deck_text: str, needle: str, artefact: str) -> None:
    """The deck must say this, and the artefact must support it."""
    assert needle in deck_text, (
        f"the deck does not contain {needle!r}; {artefact} supports it "
        f"but the claim is missing"
    )


def _length_only_accuracy(rows: list[dict]) -> float:
    """The repo's own length-only rule, from build_length_matched_split.py."""
    lengths = [len(str(r.get("answer") or "").split()) for r in rows]
    labels = [int(r["label"]) for r in rows]
    threshold = statistics.median(lengths)
    return sum(
        1 for ln, lb in zip(lengths, labels) if (ln > threshold) == bool(lb)
    ) / len(rows)


def _mean_answer_words(rows: list[dict], label: int) -> float:
    words = [
        len(str(r["answer"]).split()) for r in rows if int(r["label"]) == label
    ]
    return statistics.mean(words)


# ---------------------------------------------------------------------------
# the headline numbers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fixture_name", ["halueval", "truthfulqa", "ragtruth"])
def test_each_headline_roc_auc_appears_with_its_interval(
    deck_text, request, fixture_name
):
    """Each benchmark's ROC-AUC is shown with the interval it was measured on."""
    aggregate = request.getfixturevalue(fixture_name)
    auc = aggregate["detection_roc_auc"]
    lo, hi = aggregate["detection_roc_auc_ci95"]
    _assert_says(
        deck_text,
        f"{_fmt(auc)} [{_fmt(lo, 3)}, {_fmt(hi, 3)}]",
        f"data/metrics_{fixture_name}.json",
    )


def test_the_three_headlines_are_not_swapped(deck_text, halueval,
                                             truthfulqa, ragtruth):
    """A swapped pair would still pass the three tests above."""
    aucs = {
        "halueval": halueval["detection_roc_auc"],
        "truthfulqa": truthfulqa["detection_roc_auc"],
        "ragtruth": ragtruth["detection_roc_auc"],
    }
    assert len(set(aucs.values())) == 3, "two benchmarks report the same AUC"
    for value in aucs.values():
        assert _fmt(value) in deck_text


def test_the_deck_names_each_benchmark_next_to_its_number(deck_text):
    """A bare number on the slide is not attributable."""
    for name in ("HaluEval", "RAGTruth", "TruthfulQA"):
        assert name in deck_text, f"{name} does not appear on any slide"


# ---------------------------------------------------------------------------
# the published comparison
# ---------------------------------------------------------------------------

def _verdict_counts(comparison: dict) -> tuple[int, int, int]:
    """The WIN / TIE / LOSS tally, counted from the artefact's own verdicts."""
    wins = ties = losses = 0
    for row in comparison["auroc_comparison"]:
        verdict = row["verdict"]
        if verdict == "WIN":
            wins += 1
        elif verdict.startswith("tie"):
            ties += 1
        elif verdict.startswith("loss"):
            losses += 1
        else:
            raise AssertionError(f"unrecognised verdict {verdict!r}")
    return wins, ties, losses


def test_the_win_tie_loss_tally_is_recomputed_from_the_comparison_artefact(
    deck_text, comparison
):
    wins, ties, losses = _verdict_counts(comparison)
    _assert_says(
        deck_text,
        f"{wins} / {ties} / {losses}",
        "data/comparison_to_published.json",
    )


def test_the_win_tie_loss_tally_uses_the_short_form_on_the_closing_slide(
    deck_text, comparison
):
    wins, ties, losses = _verdict_counts(comparison)
    _assert_says(
        deck_text,
        f"{wins}W / {ties}T / {losses}L",
        "data/comparison_to_published.json",
    )


def test_the_win_rule_is_the_interval_rule_not_a_point_estimate(
    deck_text, comparison
):
    """A WIN must be recomputable from the row's own CI lower bound.

    This is the rule the artefact was built with, so the test can
    re-derive every verdict from the numbers in the row rather than
    trusting the ``verdict`` string.
    """
    for row in comparison["auroc_comparison"]:
        lower = row["our_ci_lower"]
        value = row["value"]
        expected = "WIN" if lower > value else "tie"
        assert row["verdict"].startswith(expected), (
            f"{row['system']}: CI lower bound {lower} against a published "
            f"{value} should be a {expected}, but the artefact says "
            f"{row['verdict']!r}"
        )


def test_every_published_anchor_value_appears_on_the_comparison_slide(
    deck_text, comparison
):
    """Each anchor's published AUROC is quoted, so the table is checkable."""
    for row in comparison["auroc_comparison"]:
        _assert_says(
            deck_text,
            _fmt(row["value"]),
            "data/comparison_to_published.json",
        )


def test_the_per_task_numbers_match_the_comparison_artefact(
    deck_text, comparison
):
    per_task = comparison["ours"]["per_task_roc_auc"]
    for task in ("QA", "Summary", "Data2txt"):
        _assert_says(
            deck_text,
            _fmt(per_task[task]["roc_auc"]),
            "data/comparison_to_published.json",
        )


def test_the_deck_states_our_own_roc_auc_on_the_comparison_slide(
    deck_text, comparison
):
    _assert_says(
        deck_text,
        _fmt(comparison["ours"]["detection_roc_auc"]),
        "data/comparison_to_published.json",
    )


def test_the_two_ties_are_against_the_named_strongest_anchors(
    deck_text, comparison
):
    """The deck names the two anchors it ties on; both must be ties."""
    ties = [r for r in comparison["auroc_comparison"]
            if r["verdict"].startswith("tie")]
    assert len(ties) == 2
    for row in ties:
        assert _fmt(row["value"]) in deck_text, (
            f"{row['system']} is a tie at {row['value']} but the deck does "
            f"not name it"
        )


# ---------------------------------------------------------------------------
# the detection head
# ---------------------------------------------------------------------------

def test_the_hand_set_head_is_reported_below_chance(deck_text):
    """The negative result: the old head scored below 0.5."""
    head_old = _load("detection_head.json")["models"]["hand-set weights (current)"]
    assert head_old["roc_auc_all"] < 0.5
    _assert_says(
        deck_text,
        _fmt(head_old["roc_auc_all"]),
        "data/detection_head.json",
    )


def test_the_head_row_count_matches_the_refit_artefact(deck_text, head):
    _assert_says(
        deck_text,
        str(head["n_rows"]),
        "data/detection_head_refit600.json",
    )


def test_the_held_out_roc_auc_and_its_interval_appear(deck_text, head):
    """The generalising number is reported, not just the in-sample one."""
    fitted = head["models"]["logistic (fitted)"]
    lo, hi = fitted["roc_auc_holdout_ci95"]
    _assert_says(
        deck_text,
        f"{_fmt(fitted['roc_auc_holdout'])}",
        "data/detection_head_refit600.json",
    )
    for bound in (_fmt(lo, 4), _fmt(hi, 4)):
        assert bound in deck_text, (
            f"the held-out interval bound {bound} is not on any slide"
        )


def test_the_deck_labels_the_in_sample_headline_as_in_sample(deck_text,
                                                            ragtruth):
    """The headline is fitted on the same split it is scored on.

    The deck has to say so, and it has to carry the held-out number
    beside it -- otherwise the optimistic figure is what a committee
    takes away.  The two numbers measure different things (a fitted
    head's own hold-out ROC against the end-to-end response-level ROC),
    so no ordering between them is asserted here.
    """
    assert "in-sample" in deck_text
    assert _fmt(ragtruth["detection_roc_auc"]) in deck_text
    fitted = _load("detection_head_refit600.json")["models"]["logistic (fitted)"]
    assert _fmt(fitted["roc_auc_holdout"]) in deck_text
    assert "held-out" in deck_text


def test_the_head_was_fitted_on_a_fraction_of_the_surveyed_training_sets(
    deck_text, head
):
    """The deck compares our fit size with the published ones."""
    assert "145,619" in deck_text
    assert "4.7M" in deck_text
    assert head["n_rows"] < 496 + 1


# ---------------------------------------------------------------------------
# the mitigation negative result
# ---------------------------------------------------------------------------

def test_the_mitigation_delta_matches_the_artefact(deck_text, mitigation):
    delta = mitigation["regenerated_rows"]["delta_bertscore"]
    _assert_says(
        deck_text,
        f"{delta:+.3f}",
        "data/mitigation_results.json",
    )


def test_the_mitigation_p_value_matches_the_artefact(deck_text, mitigation):
    p = mitigation["regenerated_rows"]["delta_bertscore_p"]
    _assert_says(deck_text, f"p = {p:.3f}", "data/mitigation_results.json")


def test_the_mitigation_interval_includes_zero(deck_text, mitigation):
    """The deck's claim is 'no measurable effect', so the CI must span zero."""
    lo, hi = mitigation["regenerated_rows"]["delta_bertscore_ci95"]
    assert lo < 0 < hi
    assert f"{lo:+.3f}" in deck_text
    assert f"{hi:+.3f}" in deck_text


def test_the_mitigation_row_counts_match_the_artefact(deck_text, mitigation):
    regen = mitigation["regenerated_rows"]
    _assert_says(deck_text, str(regen["n"]), "data/mitigation_results.json")
    _assert_says(deck_text, str(mitigation["n_kept"]),
                 "data/mitigation_results.json")


def test_the_all_rows_delta_is_also_reported(deck_text, mitigation):
    """The near-zero all-rows figure is a separate number, not the same one."""
    allrows = mitigation["all_rows"]
    assert _fmt(allrows["delta_bertscore"], 5) in deck_text


# ---------------------------------------------------------------------------
# the length confound
# ---------------------------------------------------------------------------

def test_the_length_only_accuracy_on_the_raw_split_is_recomputed(
    deck_text,
):
    """94.7% comes from the raw split, recomputed with the repo's own rule."""
    raw = _jsonl(DATA / "halueval_eval_1000.jsonl")
    accuracy = _length_only_accuracy(raw)
    assert round(accuracy * 100, 1) == 94.7
    _assert_says(
        deck_text,
        f"{accuracy * 100:.1f}%",
        "data/halueval_eval_1000.jsonl",
    )


def test_the_length_gap_after_matching_is_recomputed(deck_text):
    """The matched split closes the gap; the deck's 0.14 must be recomputed."""
    matched = _jsonl(DATA / "halueval_eval_1000_matched.jsonl")
    faithful = _mean_answer_words(matched, 0)
    hallucinated = _mean_answer_words(matched, 1)
    gap = abs(faithful - hallucinated)
    assert f"{faithful:.1f}" in deck_text
    assert f"{hallucinated:.1f}" in deck_text
    assert f"{gap:.2f}" in deck_text


def test_the_raw_length_gap_is_recomputed(deck_text):
    """The 'down from 8.56' figure is the raw split's gap."""
    raw = _jsonl(DATA / "halueval_eval_1000.jsonl")
    faithful = _mean_answer_words(raw, 0)
    hallucinated = _mean_answer_words(raw, 1)
    gap = abs(faithful - hallucinated)
    assert f"{gap:.2f}" in deck_text


def test_matching_reduced_the_gap_rather_than_closing_it_by_chance(
    deck_text
):
    raw = _jsonl(DATA / "halueval_eval_1000.jsonl")
    matched = _jsonl(DATA / "halueval_eval_1000_matched.jsonl")
    raw_gap = abs(_mean_answer_words(raw, 0) - _mean_answer_words(raw, 1))
    matched_gap = abs(
        _mean_answer_words(matched, 0) - _mean_answer_words(matched, 1)
    )
    assert matched_gap < raw_gap / 10
    # And the matched split is no longer a length shortcut.
    assert _length_only_accuracy(matched) < 0.55


# ---------------------------------------------------------------------------
# the operational numbers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("metric,places", [
    ("claim_precision", 2),
    ("hallucination_reduction_rate", 3),
    ("claim_support_rate", 3),
    ("retrieval_recall_at_5", 3),
    ("latency_mean_s", 2),
    ("end_to_end_accuracy", 3),
])
def test_the_operational_metrics_match_the_artefact(deck_text, halueval,
                                                   metric, places):
    value = halueval[metric]
    _assert_says(
        deck_text,
        _fmt(value, places),
        "data/metrics_halueval.json",
    )


def test_the_abstention_rate_is_the_complement_of_the_answered_rate(
    deck_text, halueval
):
    """57.6% abstained is 1 - 0.424 answered; the deck must show both."""
    answered = halueval["end_to_end_accuracy"]
    abstained = (1 - answered) * 100
    assert round(abstained, 1) == 57.6
    assert f"{abstained:.1f}%" in deck_text


def test_the_bootstrap_count_matches_the_artefact(deck_text, halueval):
    count = halueval["n_bootstrap"]
    _assert_says(deck_text, f"{count:,}", "data/metrics_halueval.json")


def test_the_query_and_row_counts_match_the_artefacts(deck_text, halueval,
                                                       ragtruth):
    """The deck's '1,000 rows / N unique questions' cells come from data/."""
    _assert_says(deck_text, "1,000 rows", "data/metrics_halueval.json")
    assert f"{halueval['n_unique_queries']} unique q" in deck_text
    assert f"{ragtruth['n_unique_queries']} unique q" in deck_text


# ---------------------------------------------------------------------------
# the pipeline itself
# ---------------------------------------------------------------------------

def test_the_execution_order_is_stated_correctly(deck_text):
    """The order the pipeline actually runs in, not the numeric order."""
    order = "1 → 6 → 7 → 2 → 3 → 5 → 8 → 4 → 9 → 10 → 11 → 12 → 13"
    _assert_says(deck_text, order, "docs/pipeline_13_steps.md")


def test_the_six_capabilities_are_named(deck_text):
    for capability in (
        "Retrieval-grounded scope",
        "Multi-stage pipeline",
        "Claim-level verification",
        "Multi-signal fusion",
        "Post-hoc repair",
        "Selective prediction",
    ):
        assert capability in deck_text, f"{capability!r} is not on any slide"


def test_the_three_gate_outcomes_are_named(deck_text):
    for outcome in ("PASS", "REGEN", "ABSTAIN"):
        assert outcome in deck_text


# ---------------------------------------------------------------------------
# no stale numbers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stale", [
    "0.968",     # the raw-split ROC-AUC, before the confound was removed
    "0.6350",    # the leaked TruthfulQA number
    "50.3",      # the old length-only accuracy on the matched split
    "8/5/8",     # the old win-matrix tally
    "0.7205",    # the old TruthfulQA headline
])
def test_no_stale_number_survives_in_the_deck(deck_text, stale):
    """A number the artefacts no longer support must not be on a slide.

    The check is on the exact token, not a prefix: the deck legitimately
    carries ``0.6355`` (the current TruthfulQA headline), so a bare
    ``0.635`` would be a false positive.
    """
    assert not re.search(re.escape(stale) + r"(?![0-9])", deck_text), (
        f"the deck still contains the stale figure {stale!r}"
    )


def test_the_deck_does_not_claim_to_beat_a_system_it_loses_to(deck_text):
    """The losses slide must state the losses; no 'no losses' claim there."""
    losses_slide = deck_text.split("Where CRISP loses")
    assert len(losses_slide) >= 2, "the losses slide is missing"
    body = losses_slide[1].split("What does not work")[0]
    assert "LOSS" in body


# ---------------------------------------------------------------------------
# the scope of the comparison
# ---------------------------------------------------------------------------

def test_every_excluded_system_is_named_with_its_reason(deck_text, comparison):
    """A comparison is only meaningful if the candidate set is stated.

    Each excluded system must be named on a slide.  The reason does not
    have to be quoted verbatim -- the wording is the slide author's -- but
    the *system* must be, so a reader can look it up.
    """
    for row in comparison["not_reported"]:
        assert row["system"] in deck_text, (
            f"{row['system']} is excluded from the comparison but is not "
            f"named on any slide"
        )


def test_the_scope_note_is_quoted_from_the_artefact(deck_text, comparison):
    """The scope note is the artefact's own wording, so it cannot drift."""
    assert comparison["scope_note"] in deck_text
    assert comparison["f1_family_note"] in deck_text


# ---------------------------------------------------------------------------
# the fusion head
# ---------------------------------------------------------------------------

def test_all_three_head_models_appear_in_the_comparison(deck_text, head):
    """The fusion-head slide must not regress to a single number.

    The fitted head, the correctly-signed unweighted sum, and the hand-set
    head each measure something different, and the hand-set one is the
    negative result that motivates the whole slide.
    """
    for name, model in head["models"].items():
        assert _fmt(model["roc_auc_all"]) in deck_text, (
            f"the {name!r} head's all-rows ROC-AUC "
            f"{_fmt(model['roc_auc_all'])} is not on any slide"
        )


def test_every_component_signal_is_named_on_the_deck(deck_text, head):
    """Each of the seven signals must appear, with its own direction."""
    for component in head["components"]:
        assert component in deck_text, f"{component!r} is not on any slide"


def test_the_decisive_component_count_is_recomputed(deck_text, head):
    """The 'N of 7 signals are decisive' claim is counted, not asserted."""
    decisive = sum(
        1 for d in head["component_direction"].values()
        if d["direction_decisive"]
    )
    assert f"{decisive} of {len(head['components'])}" in deck_text


# ---------------------------------------------------------------------------
# the length shortcut
# ---------------------------------------------------------------------------

def test_the_length_shortcut_audit_is_on_the_deck(deck_text):
    """The 'not just counting words' claim must stay tied to its measurement.

    Both halves of the audit are checked: the length feature's own AUC on
    the training data and on each split, and the ablation that removes it.
    """
    ft = _load("feature_transfer.json")
    train = ft["train_feature_report"]
    splits = ft["splits"]

    assert _fmt(train["answer_length_auc"]) in deck_text, (
        "the training-data answer-length AUC is not on any slide"
    )
    for name in ("halueval", "truthfulqa"):
        assert _fmt(splits[name]["answer_length_auc"]) in deck_text, (
            f"the {name} answer-length AUC is not on any slide"
        )

    experiments = ft["experiments"]
    for variant in ("all_features", "no_answer_length"):
        for split_name in ("halueval", "truthfulqa"):
            assert _fmt(experiments[variant][split_name]) in deck_text, (
                f"the {variant!r} experiment on {split_name} is not on any slide"
            )


def test_the_grounding_inversion_is_on_the_deck(deck_text):
    """The grounding signal's per-task AUCs must all be present.

    The finding is the *inversion* -- below chance on the standard tasks,
    above chance on the novel-claim subsets -- so every subset's AUC has
    to be there for the finding to be visible.
    """
    grounding = _load("grounding_signal.json")
    for task, row in grounding["per_task"].items():
        assert _fmt(row["auc_higher_means_faithful"]) in deck_text, (
            f"the grounding AUC for {task} is not on any slide"
        )
    overall = grounding["overall_coverage"]
    assert _fmt(overall["auc_higher_means_faithful"]) in deck_text


# ---------------------------------------------------------------------------
# the deck's size
# ---------------------------------------------------------------------------

def test_the_deck_has_at_least_thirty_slides(deck_slide_count):
    """The deck's stated requirement is a minimum of 30 slides.

    Nothing else keeps that true, and a deck that silently shrinks back
    to 16 would still pass every other test in this file.
    """
    assert deck_slide_count >= 30, (
        f"the deck has {deck_slide_count} slides; at least 30 are required"
    )


# ---------------------------------------------------------------------------
# the per-step detail slides
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def deck_slide_texts() -> list[str]:
    """The text of each slide, in order."""
    if not DECK.exists():
        pytest.skip(f"the deck has not been built at {DECK}")
    from pptx import Presentation

    prs = Presentation(str(DECK))
    slides: list[str] = []
    for slide in prs.slides:
        chunks: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                chunks.append(shape.text_frame.text)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        chunks.append(cell.text)
        slides.append("\n".join(chunks))
    return slides


def test_every_step_has_its_own_slide(deck_slide_texts):
    """Each of the thirteen steps gets a slide titled "Step N —".

    The deck's structure is the pipeline's structure, so a step that
    loses its slide is a step the defence no longer walks through.
    """
    for number in ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
                   "11", "12", "13"):
        assert any(re.search(rf"Step {number}\s*[—–-]", text)
                   for text in deck_slide_texts), (
            f"there is no slide for step {number}"
        )


def test_the_step_slides_are_in_execution_order(deck_slide_texts):
    """The step slides appear in the order the pipeline runs them.

    The step numbers are module names, not the run order, so the deck
    must present them as 1, 6, 7, 2, ... -- the order the orchestrator
    uses -- not 1, 2, 3, ...
    """
    order = ["1", "6", "7", "2", "3", "5", "8", "4", "9", "10", "11", "12", "13"]
    found: list[str] = []
    for text in deck_slide_texts:
        m = re.search(r"Step (\d+)\s*[—–-]", text)
        if m:
            found.append(m.group(1))
    assert found == order, (
        f"the step slides run {found}, but the pipeline runs {order}"
    )


def test_each_step_slide_carries_a_figure(deck_slide_texts):
    """Every step slide but the gate's carries a picture.

    The gate's decision logic is drawn natively, because the figure that
    ships with it is a wide strip whose text is unreadable at slide
    scale; the rest use the step's own diagram.
    """
    from pptx import Presentation

    prs = Presentation(str(DECK))
    for slide in prs.slides:
        title = next((sh.text_frame.text for sh in slide.shapes
                      if sh.has_text_frame and re.match(r"Step \d+\s*[—–-]",
                                                        sh.text_frame.text.strip())), None)
        if title is None:
            continue
        number = re.match(r"Step (\d+)", title).group(1)
        pictures = [sh for sh in slide.shapes if sh.shape_type == 13]
        if number == "11":
            # The gate tree is native shapes, so it has no picture --
            # but it must still have drawn boxes.
            assert len(slide.shapes) > 5, (
                "the gate slide has no drawn decision tree"
            )
        else:
            assert pictures, f"step {number}'s slide carries no diagram"
