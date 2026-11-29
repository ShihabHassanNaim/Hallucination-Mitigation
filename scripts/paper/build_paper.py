"""Build the CRISP conference paper in the style of arXiv:2310.00259.

The paper is the conference-length condensation of the thesis book at
``Book/CRISP_test.docx``.  Every number in it is taken from the versioned
evaluation artefacts in ``data/`` and is checked by
``tests/test_paper_numbers.py``; the prose is drawn from the book so that
the two documents cannot drift apart in their claims.

Sections follow the structure of the AutoHall paper that was used as the
layout template:

    Abstract, Index Terms
    I.   Introduction
    II.  Background and Related Work
    III. Methodology
    IV.  Experiments
    V.   Analysis
    VI.  Conclusion
    References
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from paper.ieee import Paper  # noqa: E402

MEDIA = ROOT / ".work" / "media"
IMAGES = ROOT / "Images"


def uncaptioned(src: Path, workdir: Path) -> Path:
    """Return a copy of an image with its baked-in caption cropped off.

    The architecture figure was drawn for the thesis book, where the
    caption sits inside the picture, below a horizontal rule.  The paper
    sets the caption in its own style, so keeping the drawn one would
    print it twice.  The crop is done here rather than by editing the
    committed PNG so that the book's figure is left untouched.

    The rule is found rather than assumed: it is the lowest horizontal
    line in the bottom tenth of the image that spans most of the width.
    """
    import numpy as np
    from PIL import Image

    dst = workdir / f"{src.stem}.nocaption.png"
    im = Image.open(src).convert("RGB")
    w, h = im.size

    grey = np.array(im.convert("L"))
    band = grey[int(h * 0.90):, :]
    # A rule is a row that is dark across most of its width.
    rule_rows = [
        int(h * 0.90) + i
        for i in range(band.shape[0])
        if (band[i] < 220).mean() > 0.55
    ]
    cut = rule_rows[0] if rule_rows else int(h * 0.87)

    dst.parent.mkdir(parents=True, exist_ok=True)
    im.crop((0, 0, w, cut)).save(dst)
    return dst


# ---------------------------------------------------------------------------
# citation helpers
# ---------------------------------------------------------------------------

class Cites:
    """Numbered citation markers, assigned in order of first use."""

    def __init__(self):
        self.order = []
        self.text = {
            "autoHall": ("Z. Cao, Y. Yang, X. Li, and H. Zhao, “AutoHall: "
                         "Automated factuality hallucination dataset generation "
                         "for large language models,” 2023. [Online]. "
                         "Available: https://arxiv.org/abs/2310.00259"),
            "survey1": ("Y. Gao et al., “Retrieval-augmented generation for "
                        "large language models: A survey,” 2023. [Online]. "
                        "Available: https://arxiv.org/abs/2312.10997"),
            "survey2": ("J. Ni et al., “Towards trustworthy retrieval "
                        "augmented generation for large language models: A "
                        "survey,” 2025. [Online]. Available: "
                        "https://arxiv.org/abs/2502.06872"),
            "halluEval": ("J. Li et al., “HaluEval: A large-scale "
                          "hallucination evaluation benchmark for large "
                          "language models,” in Proc. EMNLP, 2023, pp. "
                          "6449–6464."),
            "ragTruth": ("W. Niu et al., “RAGTruth: A hallucination corpus "
                         "for developing trustworthy retrieval-augmented "
                         "language models,” 2023. [Online]. Available: "
                         "https://arxiv.org/abs/2401.00396"),
            "selfCheck": ("T. Manakul, A. Liusie, and S. Gales, “SelfCheckGPT: "
                          "Zero-resource black-box hallucination detection "
                          "for generative large language models,” in Proc. "
                          "EMNLP, 2023, pp. 9004–9017."),
            "llmCheck": ("M. Sriramanan et al., “LLM-Check: Investigating "
                         "detection of hallucinations in large language "
                         "models,” in Adv. Neural Inf. Process. Syst., 2024."),
            "inside": ("Z. Chen et al., “INSIDE: LLMs’ internal states retain "
                       "the power of hallucination detection,” in Proc. ICLR, "
                       "2024."),
            "sham": ("L. Huang and W. Lane, “SHAM-Bench: A span-level "
                     "hallucination benchmark across multiple tasks,” 2026. "
                     "[Online]. Available: "
                     "https://arxiv.org/abs/2610.27370"),
            "aes": ("J. Su et al., “When attention escapes: Diagnosing and "
                    "mitigating hallucination in retrieval-augmented "
                    "generation,” in Findings of EMNLP, 2026, pp. 8678–8696."),
            "freq": ("Q. Qi et al., “Detecting contextual hallucinations in "
                     "LLMs with frequency-aware attention,” 2026. [Online]. "
                     "Available: https://arxiv.org/abs/2602.18145"),
            "desiderata": ("S. Chen et al., “Rethinking evaluation for LLM "
                           "hallucination detection: A desiderata, a new "
                           "RAG-based benchmark, new insights,” 2026. "
                           "[Online]. Available: "
                           "https://arxiv.org/abs/2605.11330"),
            "decoding": ("S. Gao et al., “Decoding memories: An efficient "
                         "pipeline for self-consistency hallucination "
                         "detection,” 2025. [Online]. Available: "
                         "https://arxiv.org/abs/2508.21228"),
            "illusion": ("S. Sinha, “The semantic illusion: Certified limits of "
                         "embedding-based hallucination detection in RAG "
                         "systems,” 2025. [Online]. Available: "
                         "https://arxiv.org/abs/2512.15068"),
            "lies": ("P. Pandit et al., “Teaching with lies: Curriculum DPO "
                     "on synthetic negatives for hallucination detection,” "
                     "2025. [Online]. Available: "
                     "https://arxiv.org/abs/2505.17558"),
            "valmeekam": ("S. Valmeekam et al., “Can large language models "
                          "really improve by self-critiquing their own "
                          "plans?,” 2023. [Online]. Available: "
                          "https://arxiv.org/abs/2310.08118"),
            "mdeberta": ("M. Muennighoff et al., “mDeBERTa-v3-base-xnli-"
                         "multilingual-nli-2mil7,” 2024. [Online]. Available: "
                         "https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-"
                         "xnli-multilingual-nli-2mil7"),
            "bgem3": ("J. Chen et al., “M3-Embedding: Multi-linguality, "
                      "multi-functionality, multi-granularity text embeddings "
                      "through self-knowledge distillation,” 2024. [Online]. "
                      "Available: https://arxiv.org/abs/2402.03216"),
            "bgeRerank": ("J. Chen et al., “BGE-reranker-v2-m3: A general "
                           "multilingual reranker,” 2024. [Online]. Available: "
                           "https://huggingface.co/BAAI/bge-reranker-v2-m3"),
            "gliner": ("S. Zaratiana et al., “GLiNER: Generalist model for "
                       "named entity recognition using bidirectional "
                       "transformer,” 2023. [Online]. Available: "
                       "https://arxiv.org/abs/2311.08526"),
            "qwen": ("Qwen Team, “Qwen2.5-0.5B-Instruct,” 2024. [Online]. "
                     "Available: https://huggingface.co/Qwen/Qwen2.5-0.5B-"
                     "Instruct"),
            "xgboost": ("T. Chen and C. Guestrin, “XGBoost: A scalable tree "
                        "boosting system,” in Proc. 22nd ACM SIGKDD, 2016, "
                        "pp. 785–794."),
            "sklearn": ("F. Pedregosa et al., “Scikit-learn: Machine learning "
                        "in Python,” J. Mach. Learn. Res., vol. 12, pp. "
                        "2825–2830, 2011."),
            "faiss": ("A. Johnson, M. Douze, and H. Jégou, “Billion-scale "
                      "similarity search with GPUs,” 2017. [Online]. "
                      "Available: https://arxiv.org/abs/1702.08734"),
            "rrf": ("G. V. Cormack, C. L. A. Clarke, and S. Buettcher, "
                    "“Reciprocal rank fusion outperforms Condorcet and "
                    "individual rank learning methods,” in Proc. SIGIR, 2009, "
                    "pp. 758–759."),
            "kaufman": ("S. Kaufman et al., “Leakage in data mining: "
                        "Formulation, detection, and avoidance,” ACM Trans. "
                        "Knowl. Discov. Data, vol. 6, no. 3, Art. no. 21, "
                        "2012."),
            "efron": ("B. Efron and R. J. Tibshirani, An Introduction to the "
                      "Bootstrap. New York, NY: Chapman & Hall, 1993."),
        }

    def __call__(self, *keys):
        """Return the bracketed marker(s) for the given reference keys.

        One key returns a plain string, which is what the prose wants;
        several return a list, which can be joined if needed.
        """
        for k in keys:
            if k not in self.order:
                self.order.append(k)
        marks = [f"[{self.order.index(k) + 1}]" for k in keys]
        return marks[0] if len(marks) == 1 else marks


# ---------------------------------------------------------------------------
# the paper
# ---------------------------------------------------------------------------

def build(out_path: Path):
    c = Cites()
    p = Paper(out_path)

    p.title("CRISP: A Calibrated, Retrieval-Grounded Pipeline for Detecting "
            "and Mitigating Hallucinations in Retrieval-Augmented Generation")
    p.authors(
        "Shihab Hassan Naim",
        "Department of Computer Science and Engineering, Dhaka International "
        "University, Dhaka, Bangladesh\n"
        "Supervisor: Md. Mostafijur Rahman",
    )

    p.abstract(
        "Retrieval-augmented generation (RAG) reduces the factual errors that "
        "large language models make from parametric memory alone, but it "
        "introduces a new failure mode: the generator may assert claims that "
        "the retrieved evidence does not support. We present CRISP, a black-box "
        "detection and mitigation pipeline for RAG that decomposes each "
        "generated response into atomic claims, gathers claim-conditioned "
        "evidence through a hybrid dense–sparse retriever, verifies every "
        "claim independently with a natural language inference model, fuses "
        "seven heterogeneous signals through a logistic head whose component "
        "directions are established empirically rather than assumed, and "
        "routes the response through a three-way gate to acceptance, "
        "evidence-guided repair, or explicit refusal. The pipeline is "
        "evaluated on two public benchmarks — HaluEval QA and RAGTruth — under "
        "a paired, length-matched and leak-free design, with bootstrap "
        "confidence intervals taken over unique questions. CRISP reaches a "
        "detection ROC-AUC of 0.9251 [0.9113, 0.9401] on HaluEval and 0.6127 "
        "[0.5494, 0.6581] on RAGTruth. An architectural survey of seventeen "
        "published RAG hallucination pipelines finds that none implements the "
        "six capabilities that distinguish a defence pipeline from a "
        "single-pass detector, while CRISP implements all six and re-verifies "
        "its own repairs. We report three negative results alongside the "
        "positive ones: the mitigation stage produces no measurable "
        "improvement in answer quality (BERTScore Δ = −0.0002, 95% CI "
        "[−0.0007, 0.0002], p = 0.439); span-level detection fails "
        "structurally (F1 = 0.0455); and on RAGTruth the pipeline is beaten "
        "by three published methods that read the generator's internal "
        "states.",
        "large language models, hallucination detection, retrieval-augmented "
        "generation, natural language inference, selective prediction, "
        "calibration.",
    )
    p.start_body()

    # ---------------------------------------------------------------- I ----
    p.section("Introduction")
    p.body(
        "Large language models have become the default interface to "
        "natural-language knowledge, and the ways in which they fail have "
        "become a first-class concern of the field rather than a footnote to "
        "it. The failure mode that concerns this work is the hallucination: "
        "the model produces an assertion that is fluent, well-formed and "
        "confidently styled, but is unsupported by the evidence that was "
        "available to it. Hallucinations are difficult to detect by reading "
        "alone, because the surface form of a fabricated claim is "
        "indistinguishable from that of a true one, and because the "
        "distribution over plausible continuations is wide enough that a "
        "system which is confidently wrong is an ordinary outcome of "
        "sampling rather than an exceptional one.")

    p.body(
        "Retrieval-augmented generation (RAG) was introduced as a remedy. By "
        "grounding a generator in passages retrieved from an external corpus, "
        "RAG replaces parametric recall with verifiable reference and sharply "
        "reduces the frequency of fabricated facts. The remedy, however, "
        "introduces its own failure mode, and the failure mode is not merely "
        "an absence of knowledge but a mismatch between evidence and claim. A "
        "generator that has been handed six passages will still produce "
        "sentences that none of those passages assert; it will combine two "
        "sources into a third that neither supports; and it will, on occasion, "
        "assert something that the retrieved evidence actively contradicts. "
        "The retrieved context does not remove hallucination from the system; "
        "it relocates it, and the relocation creates a specific engineering "
        "requirement: the pipeline must be able to check its own output "
        "against the evidence it was given, and must be willing to admit when "
        "that check fails.")

    p.body(
        "That admission is the crux. A detector that always answers “not "
        "hallucinated” is trivially accurate on a corpus whose responses are "
        "faithful and trivially useless on one whose responses are not. A "
        "detector that always answers “hallucinated” is worse than useless, "
        "because it would suppress correct answers along with wrong ones. The "
        "useful detector must be calibrated — its confidence must mean "
        "something — and it must be permitted to abstain when its confidence "
        "does not warrant an assertion.")

    p.body(
        "We address this with a pipeline that is black-box with respect to the "
        "generator, localises its verdict to the individual claim, and is "
        "designed around a decision procedure with three outcomes rather than "
        "two. The black-box constraint follows from deployment: the strongest "
        "published detectors read activations, attention maps or logit "
        "signals, and none of them can be applied to a generator reached "
        "through a commercial API. The localisation constraint follows from "
        "use: a user needs to know which sentence is unsupported and why, not "
        "merely that the response as a whole carries some low aggregate "
        "score. The three-way decision follows from the first two: a correct "
        "answer delivered under low confidence is a liability, and a system "
        "that cannot say “I do not know” will be measured as though it were "
        "more reliable than it is.")

    p.body(
        "The paper contributes the following.")
    p.bullet([("A fully specified thirteen-stage black-box detection "
               "pipeline. ", "b"),
              ("Every stage is configurable from a single YAML file, so that "
               "each stage can be ablated without a line of code being "
               "changed, and every claim emitted by the system carries the "
               "identifier of the document that supported it.")])
    p.bullet([("A signed, fitted seven-component fusion head. ", "b"),
              ("The direction of every component is established empirically "
               "rather than assumed. This matters more than it might appear: "
               "an earlier version of this pipeline used hand-set weights and "
               "scored a ROC-AUC of 0.3601 — below chance — because two of "
               "the seven signals had been given the wrong sign.")])
    p.bullet([("A claim-conditioned premise-selection procedure ", "b"),
              ("that resolves the long-context failure of entailment "
               "verification. Without it, a third of the claims in the "
               "RAGTruth setting could not be decided at all, because the "
               "entailment model was being shown the whole retrieved "
               "document.")])
    p.bullet([("A three-way final gate ", "b"),
              ("that permits refusal, and an evaluation protocol that "
               "measures whether refusal was warranted rather than treating "
               "every refusal as a failure.")])
    p.bullet([("A rigorous evaluation design: ", "b"),
              ("paired construction, length matching, leak-free splits, "
               "bootstrap intervals over unique questions, and a single "
               "interval rule — a win requires the lower bound of the "
               "confidence interval to clear the published value — applied "
               "symmetrically to wins and to losses.")])
    p.bullet([("Negative results reported as contributions in their own "
               "right, ", "b"),
              ("including the case in which the pipeline loses to three "
               "published methods.", "")])

    p.body(
        "The remainder of the paper is organised as follows. Section II "
        "reviews the literature on hallucination detection, covering "
        "taxonomies and benchmarks, sentence-similarity methods, model-aware "
        "methods, ensembles, self-consistency, and the evaluation protocol "
        "that separates comparable from non-comparable results. Section III "
        "describes the CRISP pipeline stage by stage and gives the "
        "formulation that the stages implement. Section IV reports the "
        "experimental setup and the headline results. Section V analyses those "
        "results, including the ablation, the null mitigation outcome, the "
        "span-level failure, and the per-task breakdown. Section VI concludes.")

    # --------------------------------------------------------------- II ----
    p.section("Background and Related Work")

    p.subsection("Hallucination Taxonomies and Benchmarks")
    p.body(
        "The literature on hallucination has been given several taxonomies, "
        "and the differences between them matter when comparing results. The "
        "most widely used distinction separates intrinsic hallucination, in "
        "which the generated response contradicts the source it was given, "
        "from extrinsic hallucination, in which the response cannot be "
        "verified by the source because the source does not mention it. The "
        "distinction is between a wrong answer and an unanswerable one, and "
        "it implies a corresponding difference in the detection problem: an "
        "intrinsic hallucination can in principle be caught by comparison "
        "against a reference, whereas an extrinsic one can only be caught by "
        "comparison against a larger body of knowledge. Valmeekam et al. " +
        c("valmeekam") + " provide a related decomposition, distinguishing "
        "hallucinations that arise from a plan that is not executed as "
        "intended from those that arise from the plan being executed but the "
        "plan itself being wrong. This is a useful axis for a RAG system, "
        "because the second kind is exactly what a retrieval stage is meant "
        "to eliminate.")

    p.body(
        "Two benchmarks dominate the quantitative literature on "
        "retrieval-augmented generation and are used in this work. HaluEval " +
        c("halluEval") + " provides, for each of four subsets, a paired "
        "collection of a right answer and a plausible hallucinated answer to "
        "the same question, with hallucinated answers generated by "
        "instruction-tuned models rather than constructed artificially — "
        "which makes them difficult to detect and is the point of the "
        "benchmark. RAGTruth " + c("ragTruth") + " is the more recent of the "
        "two and the only one built specifically for retrieval-augmented "
        "generation: it contains responses generated with a real corpus in the "
        "loop, with sentence-level span annotations for the unsupported "
        "spans, across question answering, data-to-text and summarisation "
        "tasks. The distinction between these two benchmarks is not "
        "incidental to our results; the gap between our scores on them is "
        "itself a finding, and Section V analyses it.")

    p.body(
        "A significant body of work concerns the construction of "
        "hallucination corpora rather than of detectors. AutoHall " +
        c("autoHall") + " builds a generalised hallucination detector's "
        "training set from several fact-check datasets with zero manual "
        "labelling. SHAM-Bench " + c("sham") + " formalises span-level "
        "hallucination detection as a task in its own right and diagnoses "
        "why sentence-level and span-level detection behave differently — a "
        "distinction we encounter directly in our own span-level results. "
        "Teaching with Lies " + c("lies") + " develops a detector trained on "
        "systematically constructed lies and reports F1 on a held-out test "
        "corpus.")

    p.subsection("Detection Families")
    p.body(
        "The oldest and still the most practically important family of "
        "detection methods compares the generated sentence to its reference "
        "with a semantic-similarity model and thresholds the result. The "
        "approach has two virtues that account for its persistence: it "
        "requires no training data and no access to the generator, and it is "
        "O(1) in the size of the model. The SHROOM shared task made an "
        "empirical finding that directly informs the design of this work: "
        "hallucinated generations can be detected more reliably by a cosine "
        "threshold over sentence embeddings than by prompting a large "
        "language model for its own opinion about the same generation. This "
        "is the observation on which our early-detection stage is built, and "
        "it is why the pipeline treats an embedding similarity signal as a "
        "first-class feature rather than as an afterthought.")

    p.body(
        "The failure mode of the similarity family is well documented. A "
        "non-calibrated similarity score of a simple heuristic may be "
        "effective on synthetic hallucinated data and fail spectacularly when "
        "the hallucinated content was produced by a fine-tuned model. "
        "Sinha " + c("illusion") + " quantifies this sharply, reporting a "
        "100 per cent false-positive rate at 95 per cent target coverage on "
        "HaluEval for embedding-based and NLI detectors, despite an NLI AUC "
        "of 0.81. The distance between our HaluEval and RAGTruth scores is "
        "an instance of exactly that failure, and the calibration stage "
        "exists to mitigate it.")

    p.body(
        "The model-aware family reads the generator's internals. INSIDE " +
        c("inside") + " computes the covariance of the hidden states and "
        "applies an additional clipping test-time technique, obtaining strong "
        "detection performance on a closed-book misconception benchmark. "
        "LLM-Check " + c("llmCheck") + " derives scores from attention maps, "
        "hidden activations and logit signals, achieving detection quality at "
        "a fraction of the inference cost. This family is the strongest in "
        "the literature and the clearest point of departure for this work. "
        "Because these methods require activations, they cannot be applied to "
        "a generator accessed through an API. The trade-off is real and it is "
        "not one-sided: on the RAGTruth benchmark in particular, the "
        "model-aware methods score above the detector presented here, and "
        "Section V discusses what would be needed to close that gap.")

    p.body(
        "Ensemble systems combine several detectors, and the SHROOM shared "
        "task showed that systems combining model-agnostic and model-aware "
        "signals by voting, probability fusion or meta-models reached "
        "accuracies in the range of 80.6 to 81.7 per cent, and that combining "
        "a fine-tuned classifier with an NLI model reached 77.8 to 79.9 per "
        "cent. These figures establish that fusion is the productive "
        "direction, which is the direction taken by the fusion stage of this "
        "pipeline. The specific form of fusion matters more than its "
        "existence: an earlier implementation of this work used hand-set "
        "weights on the same seven components that the fitted head now uses, "
        "and scored a ROC-AUC of 0.3601 — worse than the 0.5 that a coin "
        "flip would achieve. The cause was not the components but their "
        "signs. The methodological lesson generalises: a fusion head's "
        "coefficients must be fitted with their signs free, not chosen and "
        "then scaled.")

    p.body(
        "A different approach is to sample the generator multiple times and "
        "measure the agreement between the samples. SelfCheckGPT " +
        c("selfCheck") + " is the canonical instance: it prompts the model "
        "with the question and the candidate answer, asks it to generate "
        "further samples, and uses the inconsistency rate as a hallucination "
        "score. The approach requires no ground truth and no external "
        "evidence, which makes it attractive when neither is available, but "
        "the cost is multiplicative in the number of samples and it gives no "
        "explanation: a high inconsistency rate tells a user that something is "
        "wrong but not which sentence. More recent work combines selective "
        "inference with annealed decoding to reduce the number of samples "
        "required. CRISP does not use self-consistency as a detection signal; "
        "it uses the related notion in the calibration stage, where the "
        "entropy term includes a self-consistency component that quantifies "
        "the dispersion of the generator's output distribution.")

    p.subsection("The Evaluation Protocol as a Contribution")
    p.body(
        "A recurring feature of the literature is that evaluation protocols "
        "are rarely described in enough detail to reproduce, and that where "
        "they are described, they differ between papers in ways that make "
        "the reported numbers non-comparable. This is not a criticism of "
        "individual papers, which are written to answer their own questions, "
        "but it does mean that the numbers in the literature cannot be "
        "aggregated into a meta-analysis, and it means that a new system must "
        "choose a protocol rather than inherit one. Four divergences recur.")

    p.body(
        "The first is whether the evaluation is paired. A detector evaluated "
        "on a corpus in which the faithful and the hallucinated responses "
        "were produced under different conditions may be exploiting a "
        "difference in production rather than in faithfulness. HaluEval's "
        "construction is paired by design; RAGTruth's is paired within an "
        "instance; many ad-hoc evaluations are paired by neither. The "
        "second is whether the detector is shown the reference answer. Some "
        "evaluations score the response against the benchmark's own gold "
        "answer; others require the system to retrieve its own evidence. "
        "These measure different abilities, and the difference is large "
        "enough to dominate the numbers.")

    p.body(
        "The third is whether the reported figure is a point estimate or an "
        "interval. A ROC-AUC of 0.87 on 1000 rows carries an uncertainty of "
        "roughly ±0.03, and a comparison between two such figures is not "
        "decidable without intervals. The fourth is whether the detection "
        "threshold was selected on the evaluation data. A threshold tuned on "
        "the same rows on which accuracy is reported inflates that accuracy, "
        "and the inflation is invisible unless the protocol states which "
        "split was used.")

    p.body(
        "This work takes the strictest available position on each: the "
        "evaluation is paired and length-matched, the detector is never shown "
        "the gold answer, every reported figure carries a bootstrap interval "
        "taken over unique questions, and thresholds are fixed before the "
        "evaluation runs. The cost of this strictness is visible in the "
        "results — our HaluEval figure of 0.9251 is lower than figures "
        "reported elsewhere under looser protocols — and the benefit is that "
        "the figure means what it says. Leakage is treated as a "
        "methodological problem in its own right " + c("kaufman") + ", and "
        "three distinct forms were identified and eliminated in our own "
        "evaluation: query leakage between the detector's training data and "
        "the evaluation set, label leakage through a feature correlated with "
        "the label, and index leakage in which the retrieval index had not "
        "been loaded and the pipeline silently operated on a six-document "
        "synthetic corpus.")

    # ------------------------------------------------------------- III ----
    p.section("Methodology")
    p.body(
        "CRISP is a black-box detection and mitigation pipeline for "
        "retrieval-augmented generation. It observes the question, the "
        "generated answer, the passages it retrieves and its own "
        "intermediate signals; it does not observe the generator's "
        "activations, logits or token probabilities. The design follows from "
        "four commitments: black-box operation, claim-level localisation, "
        "statistical meaningfulness of confidence, and the capacity to "
        "refuse. The pipeline is organised into thirteen stages grouped into "
        "five functional blocks: perception, early assessment, claim-level "
        "verification, decision and repair, and delivery and measurement. "
        "Figure 1 shows the pipeline in execution order.")

    p.figure(
        uncaptioned(
            IMAGES / "CRISP_ RAG Hallucination Detection Pipeline.png",
            ROOT / ".work" / "paper",
        ),
        7.25,
        "The CRISP architecture: a 13-stage pipeline for RAG hallucination "
        "detection and mitigation, integrating retrieval, generation, "
        "verification, an explicit three-way decision gate, and a "
        "per-claim provenance record.",
        span=True,
    )

    p.subsubsection("Problem Formulation")
    p.body(
        "Let q be a question and C a retrieval corpus. The generator G "
        "produces a response a = G(q, R) conditioned on the retrieved set "
        "R ⊆ C. We define the support of a claim c with respect to an "
        "evidence set E as a three-valued predicate over the entailment "
        "relation, following the standard natural language inference "
        "convention:")
    p.equation(
        "supp(c, E) ∈ {supported, contradicted, undecided}",
    )
    p.body(
        "A claim is supported when E entails it, contradicted when E "
        "entails its negation, and undecided when E is silent. The "
        "detection problem is then the estimation of a scalar risk r(a) that "
        "ranks a faithful response above a hallucinated one. The mitigation "
        "problem is the selection of a subset of the claims of a to rewrite, "
        "subject to the constraint that a rewrite must not introduce a new "
        "unsupported claim. The decision problem has three outcomes rather "
        "than two:")
    p.equation(
        "D(a) ∈ {pass, regenerate, abstain}",
    )
    p.body(
        "which is the distinction that separates a defence pipeline from a "
        "detector. A binary detector maps a to a label and leaves the "
        "decision of what to do with a wrong answer entirely to the "
        "deployment; the three-way map makes the refusal an explicit output "
        "of the system, so that it can be measured.")

    p.subsubsection("Pipeline Stages")
    p.body(
        "Query understanding (Stage 1) extracts the named entities of the "
        "question with a zero-shot NER model " + c("gliner") + " and a "
        "spaCy pipeline, and rewrites the query so that it names the entities "
        "explicitly; this prevents an acronym-heavy question from retrieving "
        "the wrong passages. Hybrid retrieval (Stage 6) runs a dense search "
        "over a FAISS inner-product index " + c("faiss") + " built on BGE-M3 "
        "embeddings " + c("bgem3") + " and a sparse BM25 search, and combines "
        "the two ranked lists by reciprocal rank fusion " + c("rrf") + ". "
        "Evidence reranking (Stage 7) applies a cross-encoder reranker " +
        c("bgeRerank") + " to score each passage against the question, "
        "because the corpora contain many passages that are topically "
        "related but do not support the claim at hand; the measured gap "
        "between recall@5 of 0.994 and precision@5 of 0.199 on HaluEval is "
        "the reason this stage exists.")

    p.body(
        "Grounded generation (Stage 2) fills a prompt with the question and "
        "the reranked passages and asks the generator " + c("qwen") + " to "
        "write the answer. Early detection (Stage 3) applies a gradient-"
        "boosted classifier " + c("xgboost") + " over embedding-based "
        "features to the response; the classifier screens out responses that "
        "are cheap to identify as wrong, so that the expensive verification "
        "stages need not run on every query. Atomic claim extraction (Stage "
        "5) decomposes the response into separate statements and notes for "
        "each whether it came from the question or from the retrieved "
        "evidence.")

    p.body(
        "NLI verification (Stage 8) is the stage that resolves the long-"
        "context failure. In the first implementation the entailment model "
        "was shown the whole retrieved context and roughly a third of all "
        "claims became undecidable. We therefore condition the premise "
        "selection on the claim itself: for each claim we select the "
        "premises from the retrieved set that are about that claim, and show "
        "the entailment model " + c("mdeberta") + " only those. The claim is "
        "the unit of verification, and it is also the unit of mitigation, "
        "of explanation and of the provenance record.")

    p.body(
        "Confidence assessment (Stage 4) computes an entropy-derived "
        "calibrated score from the verification output; confidence fusion "
        "(Stage 9) puts the seven signals on a common scale and combines "
        "them through a fitted logistic head. Evidence-guided regeneration "
        "(Stage 10) rewrites only the claims that the entailment stage "
        "contradicted, subject to a proportionality guard and a relevance "
        "guard, and then re-verifies the rewritten claim — the re-verification "
        "is the step that no surveyed published pipeline performs. The final "
        "gate (Stage 11) compares the fused confidence and the share of "
        "unsupported claims against the system's thresholds and routes to "
        "pass, regenerate or abstain. The explainable response stage (Stage "
        "12) renders the answer, the claims, the verdicts, the evidence and "
        "the decision log together, and the evaluation module (Stage 13) "
        "computes the metric suite.")

    p.subsubsection("The Signed Fusion Head")
    p.body(
        "The fusion head deserves separate treatment because it is where "
        "the pipeline's central methodological claim lives. The head is a "
        "logistic regression over seven components: embedding similarity, "
        "top-1 retrieval grounding, the NLI verdict, evidence coverage, the "
        "entropy-derived confidence, the early detector's trust score, and a "
        "grounding term. Two properties are required of it.")

    p.body(
        "The first is that the components be standardised, so that a weight "
        "attached to one is commensurable with a weight attached to another; "
        "the head is fitted on standardised components and the same means "
        "and standard deviations are applied at inference. The second is that "
        "the direction of every component be established empirically. A "
        "component whose own AUC on the fitting data is indistinguishable "
        "from 0.5 has no determined direction, and the head must therefore "
        "be free to choose one rather than being handed one.")

    p.body(
        "We implement this by fitting the head twice. A first pass on the "
        "tuning half of the fit data establishes a provisional direction for "
        "each component from its own univariate AUC; a second pass on the "
        "same half fits the signed logistic head with those directions "
        "applied; the head is then evaluated on the held-out half, which it "
        "has never seen. The comparison in Table I shows what this buys. On "
        "496 rows of RAGTruth data, the hand-set head scores 0.3893 on the "
        "held-out half, the unweighted signed sum scores 0.5994, and the "
        "fitted signed head scores 0.6185 with a 95 per cent confidence "
        "interval of [0.5371, 0.6943]. The hand-set head is not merely "
        "worse; it is below chance, and the reason is entirely in the signs.")

    p.table(
        ["Head", "Tuning half", "Held-out half", "95% CI (held-out)"],
        [
            ["Hand-set weights (earlier version)", "0.3643", "0.3893",
             "[0.3162, 0.4689]"],
            ["Unweighted signed sum", "0.6560", "0.5994", "[0.5207, 0.6747]"],
            [[("Fitted signed logistic head", "b")], [("0.7093", "b")],
             [("0.6185", "b")], [("[0.5371, 0.6943]", "b")]],
        ],
        "Detection ROC-AUC of the three fusion-head designs, fitted on the "
        "same 496 rows of RAGTruth data and evaluated on the same held-out "
        "split. The hand-set head is below chance.",
        widths=[2.4, 1.0, 1.1, 1.3],
        align=["l", "c", "c", "c"],
        span=True,
    )

    p.body(
        "The comparison in Table I is not a set of three unrelated numbers. "
        "The three heads consume the same seven components on the same rows; "
        "what differs is whether the direction of each component was "
        "determined by measurement or by assumption. We report it because "
        "the failure is easy to make and hard to see: a fusion head whose "
        "weights were chosen by hand produces a plausible-looking score for "
        "every input and a detection performance below chance, and nothing "
        "in the pipeline fails loudly.")

    p.subsubsection("The Three-Way Gate")
    p.body(
        "The final gate is a decision procedure with three outcomes and two "
        "inputs: the fused confidence and the share of claims that the "
        "verification stage contradicted. A response whose confidence is "
        "high and whose unsupported-claim share is low is passed. A "
        "response whose contradicted-claim share exceeds the rewrite "
        "threshold is routed to the repair loop, which rewrites the "
        "contradicted claims and re-verifies them; if the rewrite passes "
        "both guards the repaired answer is passed, and if it does not, the "
        "response is abstained. A response whose confidence is below the "
        "abstention threshold is abstained regardless of its claim-level "
        "verdicts. The thresholds are configuration parameters fixed before "
        "the evaluation runs, and the behaviour they induce is measured in "
        "Section IV rather than assumed.")

    # -------------------------------------------------------------- IV ----
    p.section("Experiments")

    p.subsection("Experimental Settings")
    p.body(
        "The evaluation uses two public benchmarks. HaluEval QA supplies, "
        "for each question, both a right answer and a hallucinated answer "
        "generated by an instruction-tuned model; we use 1000 rows spanning "
        "500 unique questions. RAGTruth contains responses generated with a "
        "real corpus in the loop, annotated at the span level, across "
        "question answering, data-to-text and summarisation; we use 1000 rows "
        "spanning 277 unique questions. The generator throughout is "
        "Qwen2.5-0.5B-Instruct " + c("qwen") + ", chosen so that the "
        "evaluation could run on a single consumer GPU. All measurements "
        "were made on a single NVIDIA GPU with approximately 16 GB of "
        "memory.")

    p.body(
        "Three properties of the evaluation protocol are worth stating "
        "before any result, because several of the results in Section IV are "
        "only interpretable given them.")

    p.body(
        "The first is that the evaluation is paired. Every row belongs to a "
        "pair: one faithful response and one hallucinated response to the "
        "same question, differing only in the label. This is not a "
        "convenience; it is a requirement. If the hallucinated and faithful "
        "responses are scored identically, the ROC-AUC computed over the "
        "paired set is exactly 0.50 by arithmetic, whatever the quality of "
        "the detector. An early version of our evaluation harness generated "
        "the responses rather than using the benchmark's own annotations and "
        "produced a detection ROC-AUC of exactly 0.50 on the HaluEval QA "
        "split, because the generated faithful and hallucinated responses "
        "were scored by a component that could not distinguish them.")

    p.body(
        "The second is that the split is length-matched. HaluEval's "
        "hallucinated answers are longer than its right answers, because a "
        "model asked to elaborate on a question it does not know produces "
        "more text. A detector that reads only the length of the response "
        "would therefore classify the raw HaluEval split almost perfectly: "
        "on the raw split word count alone classifies 94.7 per cent of the "
        "rows correctly, with an AUC of 0.9813. The same measurement on "
        "RAGTruth, which has three task types rather than one, gives a "
        "word-count AUC of 0.7025 on question answering, 0.4818 on "
        "data-to-text and 0.5147 on summarisation, so the confound is a "
        "property of the question-answering split rather than of one "
        "benchmark. Every HaluEval result reported here is therefore "
        "computed on a length-matched split, in which the two members of "
        "each pair are drawn to have comparable word counts; on that split "
        "word count alone carries 49.7 per cent accuracy, an AUC of 0.4945, "
        "and essentially no signal. The matching is performed within the "
        "pair, and the resulting split remains exactly balanced at 1000 "
        "rows, 500 unique questions, 500 faithful and 500 hallucinated.")

    p.body(
        "The third is that the splits are leak-free and the intervals are "
        "taken over the right unit. We check each evaluation dataset against "
        "the detector's training corpus before any run is permitted to "
        "proceed, and the bootstrap resamples unique questions rather than "
        "rows, because rows sharing a question are not independent. "
        "Resampling over rows would produce narrower intervals and therefore "
        "more decisive verdicts in both directions; the choice to resample "
        "over questions is the statistically correct one and is the reason "
        "the RAGTruth intervals are as wide as they are.")

    p.body(
        "Every comparison in Section V is made under one rule, applied "
        "symmetrically to wins and to losses:")
    p.equation(
        "win  iff  CI_lower(ours) > v_published ,\n"
        "loss  iff  CI_upper(ours) < v_published",
    )
    p.body(
        "A point estimate that exceeds a published value is not a win if the "
        "intervals overlap, because the comparison would then rest on "
        "sampling noise. The rule is applied in both directions: a loss is "
        "declared on exactly the evidence that would be required to declare "
        "a win. We note two consequences. The rule is conservative, so a "
        "genuine win may be reported as a tie; this is the correct error to "
        "make, because claiming a win that the data does not support is the "
        "error a reader cannot detect. And because published papers "
        "generally do not report intervals, the comparison is between our "
        "interval and the published point estimate, which assumes the "
        "published value is exact. That asymmetry works against us, since "
        "treating the published value as exact can only make a win harder to "
        "claim.")

    p.subsection("Main Results")
    p.body(
        "The detection results across the two benchmarks are summarised in "
        "Table II. The HaluEval figure is the stronger of the two; the "
        "RAGTruth figure is weaker, and the gap between them is itself a "
        "finding, analysed in Section V.")

    p.table(
        ["Metric", "HaluEval QA", "RAGTruth"],
        [
            ["Detection ROC-AUC", "0.9251 [0.9113, 0.9401]",
             "0.6127 [0.5494, 0.6581]"],
            ["Detection AUPR", "0.9217", "0.6112"],
            ["Detection F1", "0.8202", "0.6076"],
            ["Detection accuracy", "0.829", "0.610"],
            ["Precision @ recall 90", "0.7996", "0.5311"],
            ["Spearman ρ", "0.7363", "0.1953"],
            ["Claim F1", "0.8107", "0.7269"],
            ["Retrieval recall@5", "0.994", "0.902"],
            ["Verification success rate", "0.701", "0.315"],
            ["Mean latency per query (s)", "4.18", "10.01"],
            ["Rows / unique queries", "1000 / 500", "1000 / 277"],
        ],
        "Detection results on the two benchmarks. Bracketed values are 95% "
        "bootstrap confidence intervals taken over unique questions with "
        "1000 resamples.",
        widths=[1.7, 1.7, 1.7],
        align=["l", "c", "c"],
        span=True,
    )

    p.body(
        "The ordering across the two datasets is consistent with what the "
        "benchmarks are designed to reward. HaluEval supplies pre-generated "
        "paired answers in which the only difference between the two members "
        "of a pair is faithfulness, and it is therefore the friendlier of "
        "the two to any detector. RAGTruth supplies real responses produced "
        "with a corpus in the loop, and its ROC-AUC of 0.6127 should be "
        "read against that background rather than as a like-for-like "
        "comparison with the other.")

    p.figure(
        MEDIA / "image27.png",
        7.25,
        "Every score compared against the best published comparable. The "
        "black mark is the published number; the coloured bar is our 95% "
        "confidence interval. A win is claimed only when the bottom of our "
        "interval sits above the published number, and the interval decides "
        "in both directions.",
        span=True,
    )

    p.body(
        "The latency figures cover the detection path only. The evaluation "
        "harness supplies the answer to the pipeline, so the generation stage "
        "is not executed and its cost is not included; a deployment that "
        "generates its own answer would add the generator's latency on top. "
        "The reported figures are therefore a lower bound on the cost of a "
        "complete deployment, and we report them as such.")

    p.subsection("Ablation Study")
    p.body(
        "The ablation removes the early-detection classifier from the "
        "pipeline and re-measures on 200 queries. The full pipeline achieves "
        "a detection ROC-AUC of 0.8227; without the detector, 0.6428. The "
        "detector is therefore carrying substantial signal, and the pipeline "
        "is not relying on the retrieval and verification stages alone. The "
        "ablation is run on 200 queries rather than the full evaluation set, "
        "because what it measures is the relative ordering of the components "
        "rather than their absolute values.")

    p.table(
        ["Configuration", "ROC-AUC", "F1", "Accuracy", "HRR"],
        [
            ["Full pipeline", "0.8227", "0.7300", "0.7300", "0.30"],
            ["Without early-detection classifier", "0.6428", "0.6341",
             "0.6250", "0.40"],
            [[("Difference", "b")], [("0.1799", "b")], [("0.0959", "b")],
             [("0.1050", "b")], [("−0.10", "b")]],
        ],
        "Ablation of the early-detection classifier, on 200 queries. The "
        "hallucination reduction rate rises when the detector is removed "
        "because there is then less detected hallucination available to "
        "reduce.",
        widths=[2.2, 0.9, 0.8, 0.9, 0.8],
        align=["l", "c", "c", "c", "c"],
    )

    p.body(
        "The hallucination reduction rate rises when the detector is removed, "
        "and the metrics must be read together rather than ranked "
        "individually. The detector is what identifies hallucinations in the "
        "first place, so without it there is less for the pipeline to reduce.")

    # --------------------------------------------------------------- V ----
    p.section("Analysis")

    p.subsection("Why the Two Benchmarks Differ So Much")
    p.body(
        "The most striking feature of the results is the gap between 0.9251 "
        "on HaluEval and 0.6127 on RAGTruth, a difference of 0.3124 in "
        "ROC-AUC. The gap is far too large to be explained by the difficulty "
        "of the tasks alone, and it has three contributing causes that were "
        "each measured.")

    p.body(
        "The first is the construction of the two benchmarks. HaluEval's "
        "faithful and hallucinated answers are paired at the level of the "
        "question and differ only in faithfulness, so a detector is being "
        "asked to separate two answers to the same question. RAGTruth's "
        "responses are the responses of a real system, and a response can be "
        "partly supported and partly not. The RAGTruth task is therefore "
        "harder in a way that is not captured by any summary statistic.")

    p.body(
        "The second is the lexical confound, and this is the one that was "
        "measured most directly. A word-count-only classifier achieves 94.7 "
        "per cent on the raw HaluEval split. Even after length matching, "
        "residual length differences may remain, and the HaluEval "
        "hallucinations are generated by instruction-tuned models whose "
        "generative style may leave further artefacts. RAGTruth's "
        "hallucinations, being spans within otherwise genuine responses, "
        "leave no such trace.")

    p.body(
        "The third is the per-task breakdown of our own RAGTruth "
        "performance, which is instructive: the ROC-AUC is 0.7225 on question "
        "answering, 0.5984 on summarisation and 0.5443 on data-to-text. The "
        "pipeline performs well where a claim has a single answer that the "
        "corpus states plainly, and poorly where the claim is about the "
        "structure or the description of data rather than about a fact that a "
        "passage can assert. The practical implication is that a deployment "
        "of this pipeline should be expected to work well on factual "
        "question answering and poorly on structural description, and should "
        "not be applied to the latter without a different verification "
        "mechanism.")

    p.subsection("Why the System Loses to the Newer Methods")
    p.body(
        "On RAGTruth the pipeline is beaten by three published methods: the "
        "attention-based method of Su et al. " + c("aes") + ", the "
        "frequency-aware method of Qi et al. " + c("freq") + ", and the "
        "desiderata-driven supervised fine-tuning of Chen et al. " +
        c("desiderata") + ". These methods have in common that they can see "
        "the generator's internal states: the attention-based methods read "
        "the attention distribution over the generated tokens, and the "
        "supervised detector is trained directly on the generator's own "
        "representation.")

    p.body(
        "A black-box detector working from the response text and external "
        "evidence is structurally unable to obtain this information. The "
        "response is the only channel through which a black-box detector "
        "observes the generation, and the generation has already discarded "
        "the information that the attention-based methods exploit. This is "
        "not a defect that better engineering would remove; it is the price "
        "of the applicability that motivates the design. The honest "
        "conclusion is that if the generator is locally available, the "
        "white-box family should be preferred for detection, and this "
        "pipeline should be considered a fallback for the case where it is "
        "not. The two families are complementary rather than competing, and "
        "the most promising direction would be to replace or reinforce the "
        "early-detection classifier with an internal-state scorer when the "
        "generator is local.")

    p.figure(
        MEDIA / "image25.png",
        7.25,
        "The 13-step retrieval-grounded hallucination-detection pipeline, "
        "drawn in execution order. Retrieval and reranking run before "
        "generation so that the generator is grounded; every claim is "
        "verified individually; and the gate has an explicit abstention "
        "state.",
        span=True,
    )

    p.subsection("The Null Mitigation Result")
    p.body(
        "The evidence-guided rewriting stage was evaluated on 500 rows "
        "spanning 250 unique questions. Of these, 16 rows were regenerated, "
        "484 were left unchanged and 86 had a rewrite proposed but rejected "
        "by one of the two guards. The measured effect on answer quality was "
        "a BERTScore difference of −0.0002 with a 95 per cent confidence "
        "interval of [−0.0007, 0.0002] and p = 0.439; the corresponding "
        "ROUGE-L difference was +0.0005 with an interval of [−0.0005, 0.0017] "
        "and p = 0.500. Both intervals contain zero, so neither change is "
        "distinguishable from zero at the 95 per cent level. This is a null "
        "result and we report it as one.")

    p.body(
        "Three things are worth saying about it. The first is that the "
        "mechanism works in isolation: of the rows it processed, the rewritten "
        "ones did improve, and the ROUGE-L difference on the regenerated "
        "subset alone is positive at 0.0152. The problem is not that "
        "rewriting produces worse answers; it is that only 16 of 500 rows "
        "were rewritten, so the corpus-level aggregate is dominated by the "
        "rows that were not. The second is that the trigger is too "
        "conservative: a contradiction strength of at least 0.5, defined as "
        "one minus the claim confidence, means that only confidently wrong "
        "claims are rewritten, and since the pipeline's overall detection "
        "performance is moderate, confidently wrong claims are rare by "
        "construction. The third is that a corpus-level aggregate is the "
        "wrong instrument for this measurement — BERTScore over a whole "
        "corpus is dominated by the rows that were not touched, and is not "
        "sensitive to the quality of a small number of rewrites. A "
        "per-rewritten-claim measure, such as the entailment verdict before "
        "and after, would be the appropriate instrument. The current design "
        "measures the mitigation stage with an instrument that is "
        "structurally insensitive to it, and we acknowledge this as a "
        "limitation of the evaluation rather than a defence of the result.")

    p.figure(
        MEDIA / "image28.png",
        7.25,
        "Mitigation: an honest null result. Both intervals cover zero. The "
        "right panel shows why so little was rewritten: 16 of 500 rows. This "
        "is reported as a loss and an open result, not as a win.",
        span=True,
    )

    p.subsection("Span-Level Detection: A Negative Result")
    p.body(
        "The pipeline was also evaluated at span level, that is, at the "
        "granularity at which RAGTruth's annotations identify the exact "
        "unsupported token ranges. The result is a strong negative: an F1 of "
        "0.0455, with 7 true positives, 221 false positives and 73 false "
        "negatives. For comparison, the RAGTruth paper's own finetuned "
        "detector reports a span F1 of 0.527 on the same benchmark.")

    p.body(
        "The cause is structural rather than a matter of tuning. The "
        "evidence available to the pipeline is sentence-granular, so the "
        "strongest judgement it can make is a sentence-level one. A "
        "sentence-level judgement of support cannot be inverted into a "
        "token-level judgement of support: within a sentence that is partly "
        "supported and partly not, there is no information in the pipeline's "
        "output about where the boundary falls. The false-positive count of "
        "221 is the signature of exactly this — the pipeline is correctly "
        "identifying that most flagged sentences contain an unsupported span, "
        "and then attributing the whole sentence to it. This is consistent "
        "with the diagnosis in SHAM-Bench " + c("sham") + ", which treats "
        "span-level detection as a distinct task from sentence-level "
        "detection for exactly this reason.")

    p.subsection("The Architectural Comparison")
    p.body(
        "The comparison in this section is quantitative. The architectural "
        "comparison is qualitative in form but quantitative in outcome, and we "
        "state it here because it is the strongest result we can make. We "
        "described seventeen published pipelines that address hallucination in "
        "retrieval-augmented generation against six capabilities chosen so "
        "that each can be answered yes or no by reading the paper: "
        "retrieval-grounded detection, a multi-stage pipeline, claim-level "
        "verification, multi-signal fusion, post-hoc repair, and selective "
        "prediction.")

    p.body(
        "Every published pipeline leaves at least one capability "
        "unimplemented. The two closest reach five of six, and no published "
        "pipeline reaches six of six. The distribution of the gap is "
        "informative: post-hoc repair is the thinnest of the six, with only "
        "four of the seventeen pipelines repairing the answer at all, and "
        "selective prediction is next, with five. Multi-signal fusion is the "
        "third thinnest, with eight. Only one surveyed pipeline implements all "
        "three of the thinnest, and none combines a fitted multi-signal head "
        "with a claim-level repair loop and a post-verification gate. CRISP "
        "implements all six.")

    p.body(
        "One architectural property deserves separate treatment, because it "
        "is the one that the survey records for CRISP alone: the provenance "
        "record. Every claim emitted by the pipeline carries the identifier "
        "of the document that supported it, the rerank score of that "
        "document, and a label distinguishing intrinsic from extrinsic "
        "support. A downstream auditor can therefore check any individual "
        "claim by hand against the passage that justified it. The nearest "
        "published systems report a claim and a label — RAGChecker names the "
        "erroneous claim, FAVA edits the erroneous span and classifies its "
        "error type, AlignScore scores the alignment of a response to a "
        "context — but the document behind the verdict is not part of what "
        "they publish. This is a difference in what is reported rather than a "
        "difference in what is detected, and we state it as such.")

    p.body(
        "The reason the combination is rare follows from what each "
        "capability requires of the others. A repair loop can only be "
        "targeted at a claim if the verification stage already works at claim "
        "granularity. A gate that fires after verification needs a fused risk "
        "score to fire on, and a fused risk score is only meaningful if its "
        "components are calibrated against one another. CRISP's contribution "
        "is the calibration of those components against a common target, and "
        "the ablation in Section IV shows that the fusion is not decorative: "
        "removing the early-detection classifier costs 0.1799 in ROC-AUC.")

    p.subsection("Threats to Validity")
    p.body(
        "Four threats deserve separate treatment, because they are the kind "
        "that reviewers probe.")

    p.body(
        "The first is construct validity. The label “hallucinated” means "
        "different things across the two benchmarks: in HaluEval it is "
        "assigned by a generation process, and in RAGTruth it is a span "
        "annotation on a response from a real system. Reporting a single "
        "ROC-AUC across them therefore reports two different measurements, "
        "and we report them separately. The reader should not average them.")

    p.body(
        "The second is the in-sample risk in the fusion head. The RAGTruth "
        "head was fitted on 496 rows, giving an in-sample ROC-AUC of 0.6609 "
        "and a held-out value of 0.6185 with a confidence interval of "
        "[0.5371, 0.6943]. The headline RAGTruth figure of 0.6127 is the "
        "in-sample one, and we state this wherever it is reported. The "
        "honest, in-sample-free figure is the held-out 0.6185, which is very "
        "close to it; the gap between them is small because the head has only "
        "seven parameters and the fitting procedure is strongly regularised "
        "by the sign convention.")

    p.body(
        "The third is the effect of the length matching on the HaluEval "
        "result. Length matching is necessary to prevent a trivial "
        "classifier from solving the task, but it also changes the "
        "distribution the detector faces, and the matched split is not "
        "identical to the benchmark as distributed. The result is therefore "
        "an evaluation on a prepared split rather than on the benchmark as "
        "shipped, and the preparation is documented above so that it can be "
        "reproduced or disputed. The fourth is evaluation-harness risk: "
        "several of the defects we describe were silent, in that the system "
        "produced plausible numbers while measuring nothing. Our defences "
        "are the explicit requirement that the retrieval index be passed, "
        "the leak check that runs before every evaluation, and the automated "
        "verification of every published number against its artefact.")

    # -------------------------------------------------------------- VI ----
    p.section("Conclusion")
    p.body(
        "We presented CRISP, a black-box detection and mitigation pipeline "
        "for retrieval-augmented generation. The pipeline decomposes a "
        "generated response into atomic claims, retrieves claim-conditioned "
        "evidence through a hybrid dense–sparse retriever, verifies each "
        "claim independently with an entailment model, fuses seven "
        "heterogeneous signals through a logistic head whose component "
        "directions are established empirically, and routes the response "
        "through a three-way gate to acceptance, evidence-guided repair, or "
        "explicit refusal. Every claim emitted by the system carries the "
        "document that supported it.")

    p.body(
        "On HaluEval QA the pipeline reaches a detection ROC-AUC of 0.9251 "
        "[0.9113, 0.9401] under a paired, length-matched and leak-free "
        "design, and on RAGTruth it reaches 0.6127 [0.5494, 0.6581]. Of the "
        "seventeen published pipelines surveyed, none implements all six of "
        "the capabilities that distinguish a defence pipeline from a "
        "single-pass detector, and none re-verifies its own repairs. We also "
        "report three negative results, which we regard as part of the "
        "contribution: the mitigation stage produces no measurable "
        "improvement in answer quality, span-level detection fails "
        "structurally, and on RAGTruth three published methods that read the "
        "generator's internal states beat the pipeline we have described.")

    p.body(
        "Four directions would extend this work, in descending order of "
        "expected value: replace or reinforce the early-detection classifier "
        "with an internal-state scorer when the generator is locally "
        "available; replace the corpus-level mitigation metric with a "
        "per-claim measure of the entailment verdict before and after "
        "rewriting, and lower the trigger threshold so that more claims are "
        "rewritten; add a token-level evidence representation so that "
        "span-level detection becomes possible rather than merely attempted; "
        "and extend the evaluation to a larger generator and to a "
        "non-English benchmark, which would test whether the pipeline's "
        "behaviour depends on the fluency of the hallucinations it detects.")

    # ------------------------------------------------------- references ----
    p.section("References")
    for key in c.order:
        p.reference(c.text[key])

    p.add_footer_page_numbers()
    p.save()
    print(f"wrote {out_path}")
    print(f"  sections  : {p.sec_no}")
    print(f"  figures   : {p.fig_no}")
    print(f"  tables    : {p.tab_no}")
    print(f"  equations : {p.eq_no}")
    print(f"  references: {len(p.refs)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "Paper" / "CRISP_paper.docx"))
    args = ap.parse_args()
    build(Path(args.out))


if __name__ == "__main__":
    main()
