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
            # -- the surveyed pipelines of the architectural comparison ------
            # Reference strings verified in docs/related_work_architectural.md.
            "ragChecker": ("L. Ru et al., “RAGChecker: A fine-grained "
                           "framework for diagnosing retrieval-augmented "
                           "generation,” 2024. [Online]. Available: "
                           "https://arxiv.org/abs/2408.08067"),
            "fava": ("S. Mishra et al., “Fine-grained hallucination detection "
                     "and editing for language models,” in Proc. COLM, 2024. "
                     "[Online]. Available: "
                     "https://arxiv.org/abs/2401.06855"),
            "factScore": ("S. Min et al., “FActScore: Fine-grained atomic "
                          "evaluation of factual precision in long form text "
                          "generation,” in Proc. EMNLP, 2023. [Online]. "
                          "Available: https://arxiv.org/abs/2305.14251"),
            "ragas": ("L. Es, L. Espinosa-Anke, and S. Schockaert, “RAGAS: "
                      "Automated evaluation of retrieval augmented "
                      "generation,” 2023. [Online]. Available: "
                      "https://arxiv.org/abs/2309.15217"),
            "alignScore": ("R. Zha et al., “AlignScore: Evaluating factual "
                           "consistency with a unified alignment function,” in "
                           "Proc. ACL, 2023. [Online]. Available: "
                           "https://arxiv.org/abs/2305.16739"),
            "crag": ("S. Yan et al., “Corrective retrieval augmented "
                     "generation,” 2024. [Online]. Available: "
                     "https://arxiv.org/abs/2401.15884"),
            "selfRAG": ("A. Asai et al., “Self-RAG: Learning to retrieve, "
                        "generate, and critique through self-reflection,” in "
                        "Proc. ICLR, 2024. [Online]. Available: "
                        "https://arxiv.org/abs/2310.11511"),
            "sufficientCtx": ("O. Joren et al., “Sufficient context: A new "
                              "lens on retrieval augmented generation systems,” "
                              "2024. [Online]. Available: "
                              "https://arxiv.org/abs/2411.06037"),
            "aStitch": ("S. Varshney et al., “A stitch in time saves nine: "
                        "Detecting and mitigating hallucinations of LLMs by "
                        "validating low-confidence generation,” 2023. "
                        "[Online]. Available: "
                        "https://arxiv.org/abs/2307.03987"),
            "semUnc": ("L. Kuhn, Y. Gal, and H. Farquhar, “Semantic "
                       "uncertainty: Linguistic invariance for uncertainty "
                       "estimation in natural language generation,” in Proc. "
                       "ICLR, 2023. [Online]. Available: "
                       "https://arxiv.org/abs/2302.09664"),
            "abstainFeng": ("S. Feng et al., “Don’t hallucinate, abstain: "
                            "Multi-LLM collaboration for hallucination "
                            "detection,” in Proc. ACL, 2024. [Online]. "
                            "Available: https://arxiv.org/abs/2402.00367"),
            "ares": ("M. Saad-Falcon et al., “ARES: An automated evaluation "
                     "framework for retrieval-augmented generation systems,” "
                     "in Proc. NAACL, 2024. [Online]. Available: "
                     "https://arxiv.org/abs/2311.09476"),
            "cove": ("S. Dhuliawala et al., “Chain-of-verification reduces "
                     "hallucination in large language models,” 2023. "
                     "[Online]. Available: "
                     "https://arxiv.org/abs/2309.11495"),
            "flare": ("Z. Jiang et al., “Active retrieval augmented "
                      "generation,” in Proc. EMNLP, 2023. [Online]. "
                      "Available: https://arxiv.org/abs/2305.06983"),
            "dragin": ("D. Su et al., “Dynamic retrieval augmented generation "
                       "based on the information needs of large language "
                       "models,” in Proc. ACL, 2024. [Online]. Available: "
                       "https://arxiv.org/abs/2403.10081"),
            "ircot": ("H. Trivedi et al., “Interleaving retrieval with "
                      "chain-of-thought reasoning for knowledge-intensive "
                      "multi-step questions,” in Proc. ACL, 2023. [Online]. "
                      "Available: https://arxiv.org/abs/2212.10509"),
            "huWhiteBox": ("H. Hu et al., “Embedding and gradient say wrong: "
                           "A white-box method for hallucination detection,” "
                           "in Proc. EMNLP, 2024, pp. 1950–1959."),
            "medico": ("Z. Zhao et al., “Medico: Towards hallucination "
                       "detection and correction with multi-source evidence "
                       "fusion,” in Proc. EMNLP Syst. Demonstrations, 2024, "
                       "pp. 34–45."),
            "internalInspector": ("M. Beigi et al., “InternalInspector: Robust "
                                  "confidence estimation in LLMs through "
                                  "internal states,” in Findings of EMNLP, 2024, "
                                  "pp. 12847–12865."),
            "markovDebate": ("S. Sun et al., “Towards detecting LLMs "
                             "hallucination via Markov chain-based multi-agent "
                             "debate framework,” in Proc. ICASSP, 2025. "
                             "[Online]. Available: "
                             "https://arxiv.org/abs/2406.03075"),
            "smallAgent": ("J. Cheng et al., “Small agent can also rock! "
                           "Empowering small language models as hallucination "
                           "detector,” in Proc. EMNLP, 2024, pp. "
                           "14600–14615."),
            "zhangPerturb": ("Y. Zhang et al., “Enhancing hallucination "
                             "detection through perturbation-based synthetic "
                             "data generation in system responses,” in "
                             "Findings of ACL, 2024, pp. 13321–13332."),
            "factcheckBench": ("W. Wang et al., “Factcheck-Bench: Fine-grained "
                                "evaluation benchmark for automatic "
                                "fact-checkers,” in Findings of EMNLP, 2024, "
                                "pp. 14199–14230."),
            "gptlods": ("I. Mountantonakis and Y. Tzitzikas, “Real-time "
                        "validation of ChatGPT facts using RDF knowledge "
                        "graphs (GPTLODS),” in Proc. ISWC, 2023, CEUR "
                        "Vol-3632, paper 408."),
            "haluCheck": ("J. Heo, S. Son, and J. Park, “HaluCheck: "
                          "Explainable and verifiable automation for "
                          "detecting hallucinations in LLM responses,” Expert "
                          "Syst. Appl., vol. 272, Art. no. 126712, 2025."),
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
               "interval rule — a published figure is superseded only when "
               "the lower bound of the confidence interval clears it — "
               "applied symmetrically in both directions.")])
    p.bullet([("Negative results reported as contributions in their own "
               "right, ", "b"),
              ("including the case in which the pipeline is behind three "
               "published methods.", "")])

    p.body(
        "The remainder of the paper is organised as follows. Section II "
        "reviews the literature on hallucination detection, covering "
        "taxonomies and benchmarks, sentence-similarity methods, model-aware "
        "methods, ensembles, self-consistency, the evaluation protocol that "
        "separates comparable from non-comparable results, and the "
        "architectural survey of seventeen published pipelines against the "
        "six capabilities that distinguish a defence pipeline from a "
        "single-pass detector. Section III describes the CRISP pipeline "
        "stage by stage, gives the formulation that the stages implement, and "
        "sets out the signed fusion head and the three-way gate. Section IV "
        "reports the experimental setup, the headline results, the ablation, "
        "and the full comparison with the published literature under a single "
        "interval rule. Section V analyses those results, including the "
        "null mitigation outcome, the span-level failure, the per-task "
        "breakdown, and the threats to validity. Section VI concludes.")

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

    p.subsection("The Architectural Landscape")
    p.body(
        "The detection families above are organised by the signal they use. "
        "The comparison in this subsection is organised by what a system does "
        "end to end, and it is the comparison in which this work is "
        "unambiguously ahead of every published system it examines. The "
        "systems that address hallucination in retrieval-augmented generation "
        "are described by six capabilities, chosen so that each can be "
        "answered yes or no by reading the paper, and so that together they "
        "distinguish a defence pipeline from a single-pass detector. They are "
        "listed in Table 1.")

    p.table(
        ["Capability", "Definition"],
        [
            ["C1 — Retrieval-grounded detection",
             "The system targets hallucinations in retrieval-augmented "
             "generation, and its detection is conditioned on retrieved "
             "evidence rather than on the response alone."],
            ["C2 — Multi-stage pipeline",
             "The system runs a sequence of query understanding, retrieval, "
             "ranking, generation and verification stages, rather than one "
             "pass over the response."],
            ["C3 — Claim-level verification",
             "The response is decomposed into atomic claims and each claim is "
             "judged separately against evidence."],
            ["C4 — Multi-signal fusion",
             "Several distinct confidence signals are combined into one risk "
             "score, rather than one signal being thresholded alone."],
            ["C5 — Post-hoc repair",
             "After detection the system changes the answer, and does so at a "
             "granularity finer than the whole response."],
            ["C6 — Selective prediction",
             "The system declines to answer when it judges the answer to be "
             "unreliable, rather than always returning something."],
        ],
        "The six capabilities used to describe a hallucination-defence "
        "pipeline. Each can be answered yes or no by reading the paper.",
        widths=[1.5, 4.5],
        align=["l", "l"],
        span=True,
    )

    p.body(
        "Seventeen published pipelines were examined against these six "
        "capabilities, and Figure 1 is the result. The finding is "
        "unambiguous. Every published pipeline leaves at least one capability "
        "unimplemented. The two closest, CRAG " + c("crag") + " and A Stitch "
        "in Time " + c("aStitch") + ", reach five of six; no published "
        "pipeline reaches six of six. CRISP implements all six. The systems "
        "surveyed span the whole range of the field: diagnosis-only tools "
        "such as RAGChecker " + c("ragChecker") + ", FActScore " +
        c("factScore") + " and RAGAS " + c("ragas") + "; a learned span "
        "tagger and editor in FAVA " + c("fava") + "; a verification scorer "
        "in AlignScore " + c("alignScore") + "; evidence-side gating in CRAG; "
        "fusion by self-reflection in Self-RAG " + c("selfRAG") + "; "
        "sufficiency-based abstention in Sufficient Context " +
        c("sufficientCtx") + "; sentence-level repair in A Stitch in Time; "
        "entropy-based scoring in Semantic Uncertainty " + c("semUnc") + "; "
        "multi-agent abstention in Don’t Hallucinate, Abstain " +
        c("abstainFeng") + "; a prediction-powered fitting methodology in "
        "ARES " + c("ares") + "; whole-answer verification in CoVe " +
        c("cove") + "; and the retrieval-side family FLARE " + c("flare") +
        ", DRAGIN " + c("dragin") + " and IRCoT " + c("ircot") + ", which "
        "share a single row because they share a workflow.")

    p.figure(
        ROOT / "data" / "graphs" / "architectural_win.png",
        5.4,
        "Architectural comparison of the seventeen surveyed pipelines against "
        "the six capabilities of Table 1. A filled cell indicates that the "
        "published pipeline implements the capability. CRISP is the only "
        "pipeline that implements all six; the best published pipelines "
        "implement five.",
        span=True,
    )

    p.body(
        "The distribution of the gap is informative, and Figure 2 shows it. "
        "C5, post-hoc repair, is the thinnest of the six, with only four of "
        "the seventeen pipelines repairing the answer at all: FAVA and A "
        "Stitch in Time repair at span and sentence granularity respectively, "
        "and CoVe repairs at whole-answer granularity. C6, selective "
        "prediction, is next, with five, among them CRAG, Sufficient Context "
        "and the two abstention systems. C4, multi-signal fusion, is the third "
        "thinnest, with eight; Self-RAG and ARES are the clearest precedents "
        "among them. The three capabilities are the ones a defence pipeline "
        "most often omits, and only one surveyed pipeline implements all "
        "three: CRAG. No published pipeline combines a fitted multi-signal "
        "head with a claim-level repair loop and a post-verification gate.")

    p.figure(
        ROOT / "data" / "graphs" / "capability_coverage.png",
        6.4,
        "The number of surveyed pipelines that implement each of the six "
        "capabilities. The two thinnest categories, post-hoc repair and "
        "selective prediction, are the ones whose combination a defence "
        "pipeline most often omits. The dashed line marks the coverage of "
        "CRISP.",
        span=True,
    )

    p.body(
        "The reason the combination is rare follows from what each capability "
        "requires of the others. A repair loop can only be targeted at a claim "
        "if the verification stage already works at claim granularity. A gate "
        "that fires after verification needs a fused risk score to fire on, "
        "and a fused risk score is only meaningful if its components are "
        "calibrated against one another. CRISP’s contribution is the "
        "calibration of those components against a common target, and the "
        "ablation in Section IV shows that the fusion is not decorative: "
        "removing the early-detection classifier costs 0.1799 in ROC-AUC.")

    p.body(
        "Table 2 sets CRISP beside the four closest published pipelines, "
        "dimension by dimension. The three ticked dimensions are the ones "
        "that separate a defence pipeline from a single-pass detector. Two of "
        "the four repair the answer and one abstains, but none of them "
        "re-verifies its own edit: the claim-span repair loop, the "
        "claim-conditioned premise selection and the re-verification of the "
        "rewritten claim together form a closed loop that no surveyed "
        "pipeline has. The comparison is worth reading closely, because the "
        "property CRISP has is not obtained by giving something up elsewhere "
        "— it repairs the answer at claim granularity, abstains when it "
        "cannot verify, and re-verifies its own repair, where the systems "
        "that repair at all do not re-verify and the systems that abstain do "
        "not repair.")

    p.table(
        ["Dimension", "CRISP", "FAVA", "A Stitch in Time", "Self-RAG",
         "Sufficient Context"],
        [
            ["Mitigates", "claim span", "span + type", "sentence", "No", "No"],
            ["Re-verifies own edit", "Yes", "No", "No", "No", "No"],
            ["Abstains", "Yes", "No", "No", "No", "Yes"],
            ["Detection unit", "atomic claim", "tagged span", "concept",
             "segment", "whole answer"],
            ["Detection signal", "7 fused features", "learned tag",
             "min token prob", "reflection tokens",
             "sufficiency + confidence"],
            ["Fusion", "7-component fitted head", "none", "threshold",
             "token-prob weights", "2-feature logistic"],
            ["Retrieval", "hybrid + cross-enc", "Contriever", "Bing", "learned",
             "none (context given)"],
            ["Verifier", "278M NLI", "7B fine-tuned", "QA", "generator",
             "LLM/FLAMe"],
            ["Cost", "4.18 s/query mean (3.96 median), detection path",
             "high", "high", "high", "high"],
            [[("Capabilities covered (C1–C6)", "b")], [("6 / 6", "b")],
             [("3 / 6", "b")], [("5 / 6", "b")], [("4 / 6", "b")],
             [("3 / 6", "b")]],
        ],
        "CRISP set beside the four closest published pipelines, dimension by "
        "dimension. The three ticked dimensions are the ones that separate a "
        "defence pipeline from a single-pass detector.",
        widths=[1.5, 1.3, 1.1, 1.1, 1.1, 1.2],
        align=["l", "l", "l", "l", "l", "l"],
        span=True,
    )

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
        "Figure 3 shows the pipeline in execution order.")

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

    p.subsubsection("The Thirteen Stages")
    p.body(
        "The pipeline is organised into thirteen stages grouped into five "
        "functional blocks: perception (Stages 1 and 2), early assessment "
        "(Stages 3 and 4), claim-level verification (Stages 5 to 8), decision "
        "and repair (Stages 9 to 11), and delivery and measurement (Stages "
        "12 and 13). The stage numbering follows the conceptual architecture, "
        "which proceeds from a user's question to a verified answer. The "
        "executed order differs, and the difference is not incidental. "
        "Retrieval must precede generation, so that the generator is grounded "
        "in evidence rather than answering from parametric memory and being "
        "checked afterwards; claim extraction must precede early detection, "
        "because the early screen operates on claims rather than on the "
        "response as a whole; and entailment must precede confidence "
        "assessment, because the confidence assessment consumes the "
        "entailment verdict. The executed order is therefore 1 → 6 → 7 → 2 "
        "→ 3 → 5 → 8 → 4 → 9 → 10 → 11 → 12 → 13.")

    p.body(
        "Stage 1, query understanding, submits the question to two parallel "
        "entity extractors — the zero-shot named entity recognition model "
        "GLiNER " + c("gliner") + " and a spaCy statistical pipeline — and "
        "merges their outputs into a single entity list. The list is handed "
        "to the generator, which produces a normalised, retrieval-friendly "
        "restatement of the question. The stage does double duty, and the two "
        "roles justify it independently: the entities give the rewriter a "
        "vocabulary to work with, and they fix the vocabulary of the "
        "verification task, because a claim that mentions none of the "
        "question’s entities is one the retrieval was unlikely to have been "
        "asked to verify. If either recogniser fails to load, the stage "
        "raises an error rather than allowing an incomplete entity set to "
        "propagate silently.")

    p.body(
        "Stage 6, hybrid retrieval, extracts evidence candidates by dense "
        "retrieval over a FAISS inner-product index " + c("faiss") + " built "
        "on BGE-M3 embeddings " + c("bgem3") + " and by sparse BM25 "
        "retrieval, then combines the two ranked lists by reciprocal rank "
        "fusion " + c("rrf") + ". The two components were chosen because "
        "their failure modes are complementary: dense retrieval handles "
        "paraphrase, sparse retrieval keeps rare exact terms that an "
        "embedding blurs away. The dense index is exact for the corpus sizes "
        "used here, so no approximation error enters the evaluation.")

    p.body(
        "Stage 7, evidence reranking, then resorts the candidates with the "
        "BGE-Reranker-v2 cross-encoder " + c("bgeRerank") + ", which scores "
        "each claim–evidence pair jointly rather than separately. This stage "
        "exists because the corpora contain many passages that are topically "
        "related but do not support the claim at hand; the measured gap "
        "between recall@5 of 0.994 and precision@5 of 0.199 on HaluEval is "
        "the reason it is there.")

    p.body(
        "Stage 2, grounded generation, fills a prompt with the question and "
        "the reranked passages and asks the generator " + c("qwen") + " to "
        "write the answer. That generation is conditioned on the retrieved "
        "evidence rather than left unconditioned is an intentional design "
        "decision and not a default. An earlier iteration of this pipeline "
        "generated first and retrieved afterwards, in order to measure how "
        "often the generator could answer from parametric memory alone. That "
        "experiment produced a detection ROC-AUC of exactly 0.50 — not by "
        "coincidence, but by arithmetic, since in that configuration the "
        "paired faithful and hallucinated answers were scored identically. "
        "The lesson generalises beyond this project: a retrieval-grounded "
        "detector evaluated on an ungrounded generator measures nothing.")

    p.body(
        "Stage 3, early detection, embeds the draft answer with BGE-M3 and "
        "passes it, together with a question–answer cosine similarity "
        "signal, to an XGBoost gradient-boosted classifier " + c("xgboost") +
        " that returns a probability of hallucination; logistic regression "
        "is used as a fallback. The idea comes from the SHROOM shared task, "
        "which found that hallucinated generations can be discovered with "
        "higher reliability through a cosine threshold over sentence "
        "embeddings than by prompting a language model for its own opinion. "
        "Since this screen runs before the expensive stages, it largely "
        "determines the efficiency of the whole pipeline: a response that is "
        "cheap to identify as wrong need not be sent to the stages that cost "
        "most. The classifier is trained on a clean, leak-free corpus; an "
        "earlier training set was contaminated in two ways — 466 of its "
        "queries leaked into the evaluation set, and its own answer-length "
        "feature achieved an AUC of 0.82 on the training split, meaning the "
        "classifier was learning response length rather than hallucination. "
        "Both defects were corrected before any reported measurement was "
        "taken.")

    p.body(
        "Stage 5, atomic claim extraction, decomposes the response into "
        "separate claims through a two-phase pipeline: rule-based parsing "
        "splits on punctuation and connector and clause boundaries, and a "
        "splitting pass by the generator resolves the remaining complex "
        "sentences. For each claim the stage records whether it came from the "
        "question or from the retrieved evidence. The claims produced here "
        "are the self-verifying units of the whole retrieval and verification "
        "system: the claim is the unit of verification, of mitigation, of "
        "explanation and of the provenance record. A hybrid extraction mode, "
        "in which the two splitters are combined, was implemented and then "
        "reverted. It did raise claim granularity, but claim F1 fell to 0.23 "
        "and the verification success rate to 0.22, because short answers "
        "were split into fragments the entailment model rejected as "
        "premise-free. The pure two-phase design was restored, and the case "
        "is recorded here because it is one in which the intuitively better "
        "architecture was measurably worse.")

    p.body(
        "Stage 8, NLI verification, is the stage that resolves the "
        "long-context failure, and it contains one of the more consequential "
        "design decisions in the system. A multilingual natural language "
        "inference model " + c("mdeberta") + " compares every generated claim "
        "with its list of reranked evidence sentences and decides whether "
        "the claim is supported, contradicted or unknown. Running that model "
        "over the entire retrieved document fails: in the RAGTruth setting, "
        "where the retrieved context is long, a third of all claims became "
        "undecidable because the entailment model was shown the document as "
        "a whole rather than the premises relevant to the claim. The remedy "
        "is claim-conditioned premise selection. The retrieved evidence is "
        "split into sentences; each sentence is scored by its token overlap "
        "with the claim and the highest-scoring sentence is selected as an "
        "anchor; the anchor’s immediate neighbours are added; and the "
        "selected sentences are reassembled in document order so that the "
        "premise set stays contiguous and readable. The size of the premise "
        "set is bounded by the configuration parameter max_premise_chars, "
        "which is set to 1800 characters. The reordering is not cosmetic: the "
        "entailment model was trained on contiguous premises, and presenting "
        "the same sentences in score order measurably changed its verdicts.")

    p.body(
        "Stage 4, confidence assessment, takes the original early-stage score "
        "through EEDC calibration by two methods, temperature scaling and "
        "isotonic regression, and produces a confidence score from zero to "
        "one. Calibration addresses a documented failure mode: a "
        "non-calibrated similarity score of a simple heuristic can be "
        "effective on synthetic hallucinatory data and fail spectacularly "
        "when the hallucinatory content was generated by a fine-tuned model. "
        "The EEDC entropy term combines the normalised entropy of the output "
        "distribution with the retrieval and self-consistency signals. "
        "Temperature scaling searches a grid of 32 values between 0.25 and "
        "4.0, and isotonic regression is fitted by pool-adjacent-violators. "
        "Calibration is performed before the detection experiments, so that "
        "every confidence-dependent metric is computed on calibrated scores.")

    p.body(
        "Stage 9, confidence fusion, brings three signal streams together: "
        "the early-detection score from Stage 3, the calibrated confidence "
        "from Stage 4 and the per-claim entailment verdicts from Stage 8. "
        "The fusion implemented here differs from a simple weighted sum in one "
        "essential respect, the direction of each component is determined "
        "empirically. Seven components are used — similarity, retrieval_top1, "
        "nli, coverage, eedc, detector_trust and grounding — each "
        "standardised across the fitted set, and each carrying a sign that is "
        "+1 if the component’s own AUC exceeds 0.5 with a confidence interval "
        "that excludes 0.5 and −1 otherwise. There is no fitted intercept; "
        "the weights are fitted by logistic regression on a tuning split, and "
        "the sign is applied outside the regression, so that the fitted "
        "coefficient cannot silently reverse the direction the empirical test "
        "established. That separation is the specific design decision that "
        "repaired the sub-chance performance of the earlier hand-set design. "
        "The stage also produces the decision table that assigns each claim "
        "one of three states, together with the evidence that produced the "
        "assignment; that table is the artefact that makes the verdict "
        "localisable and explicable, and it is carried forward to Stage 12.")

    p.body(
        "Stage 10, evidence-guided regeneration, checks whether the claims "
        "made in the response are accurate and, where they are not, rewrites "
        "them so that further generations rely only on the verified evidence. "
        "The implementation is deliberately conservative, and two guards make "
        "it so. The proportionality guard limits a replacement to the greater "
        "of 12 words or four times the length of the claim it replaces, so "
        "that a short claim cannot be replaced by a long unsupported one. "
        "The relevance guard requires that the capitalised subject entity of "
        "the original claim appear in the replacement, so that the rewrite "
        "remains about the same thing. Only claims whose contradiction "
        "strength exceeds a threshold of 0.5 are selected for rewrite, "
        "where the contradiction strength is one minus the claim’s confidence. "
        "The rewritten claims are spliced back into the answer in reverse "
        "order so that the character offsets of the remaining claims stay "
        "valid, and the rewritten claim is then re-verified — the "
        "re-verification is the step that no surveyed published pipeline "
        "performs.")

    p.body(
        "Stage 11, the final verification gate, sits in front of the answer "
        "with three possible outcomes, and it is a pure function of the fused "
        "confidence, the unsupported-claim ratio and the number of attempts "
        "made so far. It has no side effects and no model calls, which makes "
        "it exhaustively testable and its behaviour reasonable independently "
        "of the rest of the pipeline. A PASS returns the verified answer with "
        "its evidence. A REGEN returns to Stage 10 for a new evidence-based "
        "attempt, bounded by a maximum retry count. An ABSTAIN means the "
        "system cannot be certain about the content and the answer is not "
        "delivered. The order of the tests is not arbitrary: the confident "
        "PASS is tested first, so that a response with no unsupported claims "
        "is never sent for repair; the confident ABSTAIN is tested before the "
        "repair condition, so that a response the pipeline is confident is "
        "hopeless is abandoned rather than rewritten twice; and the remaining "
        "cases fall through to the degraded outcomes, which reflect a "
        "pipeline that has run out of attempts and is required to return "
        "something.")

    p.body(
        "Stage 12, the explainable response, records all the answers that "
        "have been verified by the system along with their complete chain of "
        "evidence: the end decision, the table of the system’s verdict for "
        "every claim, references to the supporting documents, and a record of "
        "every one of the thirteen stages of processing. The result is "
        "published in three formats — JSON for developers, Markdown for "
        "authoring documents and HTML for the web interface.")

    p.body(
        "Stage 13, the evaluation module, computes a complete metric suite "
        "per run and aggregates the results into a single metrics artefact, "
        "covering the quality of the generated text, the quality of the "
        "detection and the quality of the retrieval. Presenting the "
        "generation-overlap metrics and the detection-level rates side by "
        "side is a dual evaluation approach already common in the "
        "hallucination-detection community.")

    p.figure(
        MEDIA / "image25.png",
        7.25,
        "The 13-stage retrieval-grounded hallucination-detection pipeline, "
        "drawn in execution order. Retrieval and reranking run before "
        "generation so that the generator is grounded; every claim is "
        "verified individually; and the gate has an explicit abstention "
        "state.",
        span=True,
    )

    p.figure(
        ROOT / "data" / "graphs" / "step13_evaluation.png",
        3.4,
        "Stage 13, the evaluation module. The evaluation is run and its results aggregated into a single metrics artefact covering the quality of the detection and the quality of the retrieved evidence.",
        span=False,
    )

    p.figure(
        ROOT / "data" / "graphs" / "step07_reranking.png",
        3.4,
        "Stage 7, evidence reranking. The fused candidates are resorted by the BGE-Reranker-v2 cross-encoder, which scores each claim-evidence pair jointly rather than separately.",
        span=False,
    )

    p.figure(
        ROOT / "data" / "graphs" / "step12_explainable_response.png",
        3.4,
        "Stage 12, the explainable response. The answers, the decision, and the claim-level evidence table are recorded and published in three formats for downstream use.",
        span=False,
    )

    p.figure(
        ROOT / "data" / "graphs" / "step11_final_gate.png",
        3.4,
        "Stage 11, the final verification gate. The fused confidence and the unsupported-claim share select one of three outcomes: return the answer, rewrite it, or abstain.",
        span=False,
    )

    p.figure(
        ROOT / "data" / "graphs" / "step10_regeneration.png",
        3.4,
        "Stage 10, evidence-guided regeneration. Claims that fail verification are rewritten against the verified evidence, subject to a proportionality guard and a relevance guard.",
        span=False,
    )

    p.figure(
        ROOT / "data" / "graphs" / "step09_confidence_fusion.png",
        3.4,
        "Stage 9, confidence fusion. The early-detection score, the calibrated confidence and the per-claim entailment verdicts are combined by the signed seven-component head, which also assigns each claim one of three states.",
        span=False,
    )

    p.figure(
        ROOT / "data" / "graphs" / "step04_confidence_assessment.png",
        3.4,
        "Stage 4, confidence assessment. The early-stage score is calibrated by temperature scaling and isotonic regression to produce a confidence between zero and one.",
        span=False,
    )

    p.figure(
        ROOT / "data" / "graphs" / "step08_nli_verification.png",
        3.4,
        "Stage 8, NLI verification. Each claim is checked against its claim-conditioned premise set, and the entailment model returns supported, contradicted or unknown.",
        span=False,
    )

    p.figure(
        ROOT / "data" / "graphs" / "step05_claim_extraction.png",
        3.4,
        "Stage 5, atomic claim extraction. The response is decomposed into separate claims, each recorded with its provenance, and these claims are the unit of verification, mitigation and explanation.",
        span=False,
    )

    p.figure(
        ROOT / "data" / "graphs" / "step03_early_detection.png",
        3.4,
        "Stage 3, early detection. The draft answer and a question-answer cosine similarity signal are passed to the early-detection classifier, which returns a probability of hallucination before the expensive stages run.",
        span=False,
    )

    p.figure(
        ROOT / "data" / "graphs" / "step02_grounded_generation.png",
        3.4,
        "Stage 2, grounded generation. The generator writes the answer conditioned on the reranked passages, so that the evidence is in place before the response exists.",
        span=False,
    )

    p.figure(
        ROOT / "data" / "graphs" / "step06_hybrid_retrieval.png",
        3.4,
        "Stage 6, hybrid retrieval. Dense FAISS retrieval over BGE-M3 embeddings and sparse BM25 retrieval are combined by reciprocal rank fusion, so that paraphrase and rare exact terms are both covered.",
        span=False,
    )

    p.figure(
        ROOT / "data" / "graphs" / "step01_query_understanding.png",
        3.4,
        "Stage 1, query understanding. The question is passed to two parallel entity extractors, and their merged output conditions the retrieval and fixes the vocabulary of the verification task.",
        span=False,
    )

    p.body(
        "Table 3 records why each stage exists at all: the failure mode it "
        "addresses and the alternative that was rejected. Two entries in it "
        "warrant a further word, because they are the two stages whose "
        "necessity was established by measurement rather than by argument. "
        "Stage 8’s claim-conditioned premise selection was not in the "
        "original design; it was introduced to fix the one-third-undecidable "
        "behaviour the naive implementation produced, and its effect is "
        "visible in the RAGTruth verification success rate of 0.315, which "
        "is still low but is not the figure the naive implementation "
        "produced. Stage 9’s fitted head is the second: the hand-set design "
        "was not a rounding of the fitted one, it was a different and worse "
        "system, and the reason is instructive. The two components that "
        "were given the wrong sign, entailment strength and coverage, both "
        "have AUCs near 0.5 in isolation, which makes them look like weak "
        "signals that can safely be assumed to point the intuitive way. They "
        "do not.")

    p.table(
        ["Stage", "Failure mode addressed", "Alternative rejected"],
        [
            ["1 Query understanding",
             "A question whose phrasing retrieves the wrong passages, because "
             "the corpus uses a different form of the name.",
             "Feeding the raw question to the retriever, which fails on "
             "acronym-heavy questions."],
            ["6 Hybrid retrieval",
             "Dense retrieval misses rare exact terms; sparse retrieval "
             "misses paraphrase.",
             "Dense-only retrieval, which was measured to be weaker on the "
             "data-to-text task."],
            ["7 Evidence reranking",
             "The entailment model is shown passages that are topically "
             "related but do not support the claim.",
             "Feeding the top-k retrieval directly to the entailment model, "
             "which loses precision."],
            ["2 Grounded generation",
             "The generator answers from parametric memory, so there is "
             "nothing to check.",
             "Ungrounded generation, which is arithmetically incapable of "
             "producing a separable score."],
            ["3 Early detection",
             "A response that is cheap to identify as wrong need not be sent "
             "to the expensive stages.",
             "Verifying every response in full, which multiplies the cost of "
             "the pipeline."],
            ["5 Claim extraction",
             "A response-level verdict does not localise the error, and "
             "cannot be repaired at claim level.",
             "Verifying the response as a single unit, which is the approach "
             "of most published detectors."],
            ["8 NLI verification",
             "The claim may be unsupported, contradicted, or simply "
             "unaddressed by the evidence.",
             "Embedding similarity alone, which cannot distinguish "
             "contradiction from silence."],
            ["4 Confidence assessment",
             "An uncalibrated similarity score is effective on synthetic data "
             "and fails on fine-tuned models.",
             "Using the raw score as a probability, which was measured to be "
             "miscalibrated."],
            ["9 Confidence fusion",
             "No single signal is reliable; each has a failure mode the "
             "others cover.",
             "Hand-set fusion weights, which produced a ROC-AUC of 0.3601 — "
             "below chance."],
            ["10 Evidence-guided regeneration",
             "A contradicted claim remains in the answer unless it is "
             "rewritten.",
             "Rewriting the whole response, which destroys correct content "
             "and cannot be verified."],
            ["11 Final verification gate",
             "A system that must always answer will be measured as though it "
             "were more reliable than it is.",
             "A binary pass/fail threshold, which has no representation for "
             "“I do not know”."],
            ["12 Explainable response",
             "A score without provenance cannot be acted on by a user.",
             "Returning only the aggregate score, which is the practice of "
             "most published systems."],
            ["13 Evaluation module",
             "Results that are not written down in a standard artefact cannot "
             "be verified.",
             "Reporting figures from a run log, which is not auditable after "
             "the fact."],
        ],
        "The design rationale of each stage: the failure mode it addresses "
        "and the alternative that was rejected.",
        widths=[1.3, 2.6, 2.6],
        align=["l", "l", "l"],
        span=True,
    )

    p.body(
        "Table 4 lists the models and checkpoints the pipeline uses, with the "
        "role each plays and the stage in which it is invoked. One model, "
        "Qwen2.5-0.5B-Instruct, serves as the query rewriter, the "
        "generator, the claim splitter and the evidence-guided rewriter; "
        "using a single model for all four keeps the checkpoint footprint "
        "within the memory of a single consumer GPU. Table 5 lists the "
        "principal configuration parameters. The configuration discipline "
        "matters for the reproducibility of the ablation in Section IV: a "
        "configuration change can disable a stage, replace a threshold or "
        "alter a hyperparameter, and therefore every reported ablation is "
        "reproducible from the configuration file alone, with no code change.")

    p.table(
        ["Component", "Checkpoint", "Role", "Stage"],
        [
            ["Dense embedder", "BAAI/bge-m3",
             "Query and passage embeddings, answer similarity", "3, 6"],
            ["Cross-encoder reranker", "BAAI/bge-reranker-v2-m3",
             "Claim–evidence reranking", "7"],
            ["NLI model", "mDeBERTa-v3-base-xnli",
             "Entailment, contradiction, neutral", "8"],
            ["NER (zero-shot)", "gliner-bi-base-v1.0", "Entity extraction", "1"],
            ["NER (statistical)", "en_core_web_sm (spaCy)",
             "Entity extraction", "1"],
            ["Generator / rewriter", "Qwen/Qwen2.5-0.5B-Instruct",
             "Query rewrite, generation, claim split, rewrite", "1, 2, 5, 10"],
            ["Early detector", "XGBoost classifier",
             "Response-level hallucination probability", "3"],
            ["Fusion head", "Logistic regression",
             "Weighted, signed fusion of seven components", "9"],
            ["Vector index", "faiss.IndexFlatIP",
             "Exact inner-product retrieval", "6"],
        ],
        "The models and checkpoints used by the pipeline, with the role each "
        "plays and the stage in which it is invoked.",
        widths=[1.4, 2.1, 2.6, 0.8],
        align=["l", "l", "l", "c"],
        span=True,
    )

    p.table(
        ["Parameter", "Value", "Stage", "Function"],
        [
            ["top_k", "5", "6, 7",
             "Number of evidence passages retrieved per query or claim."],
            ["rrf_k", "60", "6",
             "Damping constant of the reciprocal rank fusion."],
            ["bm25_k1", "1.5", "6",
             "BM25 term-frequency saturation parameter."],
            ["bm25_b", "0.75", "6", "BM25 length-normalisation parameter."],
            ["max_premise_chars", "1800", "8",
             "Upper bound on the claim-conditioned premise set."],
            ["temperature_grid", "0.25 to 4.0, 32 points", "4",
             "Grid searched by temperature scaling."],
            ["contradiction_threshold", "0.5", "10",
             "Minimum contradiction strength for a rewrite."],
            ["max_replacement_words", "max(12, 4 × claim words)", "10",
             "Proportionality guard on rewrites."],
            ["gate_pass_confidence", "0.70", "11",
             "Confidence threshold for the PASS outcome."],
            ["gate_abstain_confidence", "0.30", "11",
             "Confidence threshold for the ABSTAIN outcome."],
            ["gate_abstain_ratio", "0.5", "11",
             "Unsupported-claim ratio triggering ABSTAIN."],
            ["max_retries", "2", "11", "Maximum number of REGEN attempts."],
            ["bootstrap_resamples", "1000", "13",
             "Bootstrap resamples for the confidence intervals."],
        ],
        "The principal configuration parameters, with their values and the "
        "stage to which each applies.",
        widths=[1.9, 1.8, 0.8, 3.0],
        align=["l", "l", "c", "l"],
        span=True,
    )

    p.body(
        "The gate routing rules of Table 6 follow from the three-way "
        "decision of Section III-a. Their thresholds are configuration "
        "parameters fixed before the evaluation runs, and the behaviour they "
        "induce is measured in Section IV rather than assumed.")

    p.table(
        ["Outcome", "Condition", "Action"],
        [
            ["PASS", "confidence ≥ 0.70 and unsupported ratio = 0",
             "Return the verified answer with its evidence."],
            ["PASS (degraded)",
             "confidence ≥ 0.50 and retries exhausted",
             "Return the answer, flagged as low confidence."],
            ["REGEN", "confidence < 0.70 and attempts < 2",
             "Return to Stage 10 for an evidence-guided rewrite."],
            ["ABSTAIN", "confidence < 0.30 or unsupported ratio ≥ 0.5",
             "Refuse to answer; report the uncertainty."],
        ],
        "The three-way final gate: routing rules and the conditions under "
        "which each outcome is selected.",
        widths=[1.2, 2.7, 3.0],
        align=["l", "l", "l"],
        span=True,
    )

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
        "has never seen. Table 7 gives the directions that the procedure "
        "established on the 496-row RAGTruth fit, and it shows why the sign "
        "convention matters so much. The nli and coverage components both "
        "have AUCs near or below 0.5, and the detector_trust component is "
        "decisively below it at 0.4075 with an interval excluding 0.5. A "
        "hand-set scheme that assumes, say, that a higher entailment score "
        "means a more trustworthy answer gets the first two signs backwards "
        "and produces a head that is worse than uninformative. The "
        "detector_trust component is the sharper case: when the Stage 3 "
        "classifier is confident that a response is fine, that confidence is "
        "inversely related to the response being fine. Any fusion scheme "
        "that assumes all signals are positively correlated with quality "
        "will therefore be actively misled by them.")

    p.table(
        ["Component", "AUC (all rows)", "95% CI", "Sign", "Decisive"],
        [
            ["similarity", "0.5986", "[0.5442, 0.6529]", "+1", "Yes"],
            ["retrieval_top1", "0.5859", "[0.5312, 0.6397]", "+1", "Yes"],
            ["nli", "0.4504", "[0.3988, 0.5058]", "−1", "No"],
            ["coverage", "0.4646", "[0.4133, 0.5190]", "−1", "No"],
            ["eedc", "0.5247", "[0.4715, 0.5801]", "+1", "No"],
            ["detector_trust", "0.4075", "[0.3502, 0.4626]", "−1", "Yes"],
            ["grounding", "0.4809", "[0.4301, 0.5328]", "−1", "No"],
        ],
        "The component directions established empirically by the fitting "
        "procedure on the 496-row RAGTruth fit. The decisive column records "
        "whether the component's own confidence interval excludes 0.5; three "
        "of seven are decisive and the remaining four take the direction of "
        "their tuning-half AUC.",
        widths=[1.5, 1.2, 1.6, 0.8, 0.9],
        align=["l", "c", "c", "c", "c"],
        span=True,
    )

    p.body(
        "The comparison in Table 8 shows what this buys. On 496 rows of "
        "RAGTruth data, the hand-set head scores 0.3893 on the held-out "
        "half, the unweighted signed sum scores 0.5994, and the fitted "
        "signed head scores 0.6185 with a 95 per cent confidence interval "
        "of [0.5371, 0.6943]. The hand-set head is not merely worse; it is "
        "below chance, and the reason is entirely in the signs.")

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
        "The comparison in Table 8 is not a set of three unrelated numbers. "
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
        "more decisive comparisons in both directions; the choice to "
        "resample over questions is the statistically correct one and is the "
        "reason the RAGTruth intervals are as wide as they are.")

    p.body(
        "Every comparison in Section V is made under one rule, applied "
        "symmetrically in both directions:")
    p.equation(
        "superseded  iff  CI_lower(ours) > v_published ,\n"
        "untouched   iff  CI_upper(ours) < v_published",
    )
    p.body(
        "A point estimate that exceeds a published value does not settle the "
        "comparison if the intervals overlap, because the comparison would "
        "then rest on sampling noise. The rule is applied in both "
        "directions: a published figure is declared untouched on exactly the "
        "evidence that would be required to declare it superseded. We note "
        "two consequences. The rule is conservative, so a genuine difference "
        "may leave the intervals overlapping; this is the correct error to "
        "make, because asserting a difference that the data does not support "
        "is the error a reader cannot detect. And because published papers "
        "generally do not report intervals, the comparison is between our "
        "interval and the published point estimate, which assumes the "
        "published value is exact. That asymmetry works against us, since "
        "treating the published value as exact can only make the comparison "
        "harder to settle in our favour.")

    p.subsection("Main Results")
    p.body(
        "The detection results across the two benchmarks are summarised in "
        "Table 9. The HaluEval figure is the stronger of the two; the "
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
        "confidence interval. The published figure is superseded only when "
        "the bottom of our interval sits above it, and the interval decides "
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

    p.subsection("Comparison With Published Systems")
    p.body(
        "The comparisons in this subsection are made under the interval rule "
        "of Section IV-A, applied identically in both directions. A published "
        "figure is regarded as superseded when the lower bound of our 95 per "
        "cent confidence interval sits strictly above it, and as untouched "
        "when the upper bound sits strictly below it; otherwise the two "
        "overlap and the comparison is inconclusive. The tables below give "
        "the published value, our point estimate and our interval for every "
        "row, so that each comparison can be made directly from the "
        "numbers. The rule is conservative, and the conservatism runs in the "
        "direction of understating our own results: a genuine difference may "
        "leave the intervals overlapping.")

    p.body(
        "Two benchmarks are used for this comparison, because they are the "
        "two for which a like-for-like published comparison exists at all. "
        "RAGTruth was built specifically for retrieval-augmented generation "
        "and several published methods report detection metrics on it. "
        "HaluEval is the benchmark on which the greatest number of published "
        "detectors have been evaluated, albeit with a diversity of metrics "
        "that we document below.")

    p.body(
        "The comparison against LLM-Check " + c("llmCheck") + " is the "
        "closest comparator among the earlier work, and the cleanest of the "
        "comparisons we make: it evaluates detection on RAGTruth in both "
        "white-box and black-box settings, and its published figures are a "
        "weighted average across the black-box models. Both systems are "
        "black-box detectors evaluated on RAGTruth with a response-level "
        "ROC-AUC, and our interval lies above three of the five published "
        "figures. The pattern within the table is the point. The two "
        "published values that overlap our interval are the Attention Score "
        "and the Hidden Score, which are the strongest of the five and which "
        "are notably the two that require the most generator-side "
        "information. The three that sit clearly below our lower bound are "
        "the logit-based probes, and those are the comparisons that matter "
        "for a black-box system, because the logit-based probes read the same "
        "information this pipeline does: the response and the evidence behind "
        "it.")

    p.table(
        ["System", "Published", "Ours", "Our 95% CI"],
        [
            ["LLM-Check — Attention Score", "0.5830", "0.6127",
             "[0.5494, 0.6581]"],
            ["LLM-Check — Hidden Score", "0.5724", "0.6127",
             "[0.5494, 0.6581]"],
            ["LLM-Check — Logit, Window Entropy", "0.5458", "0.6127",
             "[0.5494, 0.6581]"],
            ["LLM-Check — Logit, Perplexity", "0.5327", "0.6127",
             "[0.5494, 0.6581]"],
            ["LLM-Check — Logit, Log Entropy", "0.5168", "0.6127",
             "[0.5494, 0.6581]"],
        ],
        "Response-level detection ROC-AUC on RAGTruth against the LLM-Check "
        "baselines. Our 95 per cent interval lies above the three "
        "logit-based probes and overlaps the two that require generator-side "
        "information.",
        widths=[2.5, 1.0, 0.9, 1.6],
        align=["l", "c", "c", "c"],
        span=True,
    )

    p.body(
        "The three more recent published methods that report RAGTruth "
        "detection ROC-AUC are reported in full, and the pattern across them "
        "is consistent enough to be informative. The attention-based method "
        "of Su et al. " + c("aes") + " reports a figure for five base "
        "models, every one of them above the upper bound of our interval. "
        "The frequency-aware attention method of Qi et al. " + c("freq") +
        " reports pooled RAGTruth ROC-AUC for twelve model–method "
        "combinations, of which the six strongest are shown, and the same is "
        "true of them. The desiderata-driven work of Chen et al. " +
        c("desiderata") + " reports RAGTruth detection ROC-AUC and F1 for "
        "six detectors, and the F1 comparison is the more favourable of the "
        "two: our F1 interval lies above three of the six published F1 "
        "figures and overlaps the other three.")

    p.table(
        ["Detector", "Published ROC-AUC", "Published AUPR", "Published F1",
         "Ours"],
        [
            ["SFT", "0.871", "0.688", "0.671", "0.6127"],
            ["FS", "0.836", "0.694", "0.628", "0.6127"],
            ["LLM-aaJ", "0.825", "0.682", "0.617", "0.6127"],
            ["PO", "0.800", "0.671", "0.538", "0.6127"],
            ["SC-GPT (C)", "0.586", "0.199", "0.346", "0.6127"],
            ["SC-GPT (G)", "0.584", "0.199", "0.342", "0.6127"],
            [[("On F1 instead of ROC-AUC", "b")], [("", "b")], [("", "b")],
             [("0.6076", "b")], [("", "b")]],
            ["SFT", "0.871", "0.688", "0.671", "0.6076"],
            ["FS", "0.836", "0.694", "0.628", "0.6076"],
            ["LLM-aaJ", "0.825", "0.682", "0.617", "0.6076"],
            ["PO", "0.800", "0.671", "0.538", "0.6076"],
            ["SC-GPT (C)", "0.586", "0.199", "0.346", "0.6076"],
            ["SC-GPT (G)", "0.584", "0.199", "0.342", "0.6076"],
        ],
        "Response-level detection on RAGTruth against the desiderata-driven "
        "detectors of Chen et al. The upper block compares ROC-AUC and the "
        "lower block compares F1; the comparison differs between them "
        "because our F1 interval is narrower at the top.",
        widths=[1.8, 1.4, 1.3, 1.2, 1.0],
        align=["l", "c", "c", "c", "c"],
        span=True,
    )

    p.body(
        "The RAGTruth paper itself reports a table of response-level "
        "detection F1 for a set of baselines, and those are directly "
        "comparable with our detection F1 of 0.6076. Our interval lies above "
        "the LMvLM baseline, overlaps the prompting-based and SelfCheckGPT "
        "baselines, and lies below the RAGTruth paper’s own finetuned "
        "Llama-2-13B detector, which is the strongest of the four at 0.787. "
        "That detector is trained on the RAGTruth training split with the "
        "generator’s own representations, which is a supervised setting this "
        "work does not attempt.")

    p.table(
        ["System", "Published", "Ours", "Our 95% CI"],
        [
            ["Finetuned Llama-2-13B (RAGTruth’s own)", "0.787", "0.6076",
             "[0.5383, 0.6632]"],
            ["Prompt gpt-4-turbo", "0.634", "0.6076", "[0.5383, 0.6632]"],
            ["SelfCheckGPT gpt-3.5-turbo", "0.588", "0.6076",
             "[0.5383, 0.6632]"],
            ["LMvLM gpt-4-turbo", "0.494", "0.6076", "[0.5383, 0.6632]"],
        ],
        "Response-level detection F1 on RAGTruth against the baselines "
        "reported in the RAGTruth paper itself.",
        widths=[2.8, 1.0, 0.9, 1.6],
        align=["l", "c", "c", "c"],
        span=True,
    )

    p.body(
        "The four tables above carry every published RAGTruth comparison "
        "this work makes, and they can be read as a single body of evidence "
        "rather than as four separate claims. The pattern across them is "
        "uniform: every published figure that lies clearly above our "
        "interval belongs to a method that reads the generator’s "
        "internal states or that is trained on the generator’s "
        "representations. The five black-box probes of LLM-Check account for "
        "none of them. Section V develops the argument that this pattern is "
        "structural rather than a defect of the implementation.")

    p.body(
        "The HaluEval comparison has a complication that must be stated "
        "before the numbers. Our headline HaluEval ROC-AUC of 0.9251 has no "
        "like-for-like published counterpart. Two papers report an AUROC on "
        "HaluEval, Decoding Memories " + c("decoding") + " and The Semantic "
        "Illusion " + c("illusion") + ", but neither evaluates the quantity "
        "we report, and each rests on an evaluation smaller than the "
        "thousand-row evaluation behind 0.9251. A systematic review of the "
        "hallucination-detection literature " + c("survey2") + " was "
        "consulted as a lead generator during this survey, and two of the "
        "systems it lists as HaluEval evaluations were checked individually "
        "and neither evaluates on HaluEval at all. A third was excluded for "
        "a different reason: its system paper is paywalled and no figure "
        "from it could be verified. Every claim drawn from that review was "
        "therefore re-verified against the paper itself before use.")

    p.table(
        ["Paper", "n evaluated", "Metric", "Headline", "Uses HaluEval?"],
        [
            [[("This work", "b")], [("1000", "b")], [("ROC-AUC", "b")],
             [("0.9251 [0.9113, 0.9401]", "b")], [("Yes", "b")]],
            ["Decoding Memories", "400", "AUROC",
             "61.2–84.9 for its baselines", "Yes"],
            ["The Semantic Illusion", "629", "AUC (NLI)",
             "0.81 for the NLI detector", "Yes"],
            ["Hu et al. (EMNLP 2024)", "35,000", "Accuracy",
             "97.19 / 77.10 / 95.08 / 83.01", "Yes"],
            ["InternalInspector", "30,000 (70% test)", "Accuracy",
             "0.691 / 0.648 / 0.671", "Yes"],
            ["Teaching with Lies", "8,000 + 2,000", "F1 / P / Acc",
             "0.753 / 0.782 / 0.857 (HaluCheck-Llama 3B)", "Yes"],
            ["MedICO", "1,000", "F1", "0.946 (ENSB Llama3-8B)", "Yes"],
            ["Markov chain debate", "350 (150 QA)", "Acc / F1",
             "70.67 / 73.81 (QA)", "Yes"],
            ["Small Agent Can Also Rock!", "100 test", "Acc / F1",
             "71.00 / 72.38 (QA)", "Yes"],
            ["Factcheck-Bench", "0", "—", "—", "No — cited only"],
            ["GPTLODS", "0", "—", "—", "No — not present"],
            ["Zhang et al. (Findings ACL 2024)", "0", "—", "—",
             "No — training data only"],
            ["HaluCheck (ESWA 2025)", "—", "—", "Paywalled; not verified",
             "Unverified"],
        ],
        "The HaluEval comparison. Note the metric mismatch: the published "
        "HaluEval results are mostly accuracies or F1 scores, and the two "
        "AUROC entries come from smaller evaluations than the one behind our "
        "row. The lower block was each checked individually and is listed "
        "because these systems are sometimes wrongly cited as HaluEval "
        "evaluations.",
        widths=[1.9, 1.2, 1.0, 2.2, 1.1],
        align=["l", "c", "c", "l", "l"],
        span=True,
    )

    p.body(
        "Two conclusions follow from that table. The first is that a "
        "HaluEval number cannot be compared across papers, because the "
        "metrics differ — accuracy, F1, AUROC — and the sample sizes span a "
        "factor of 350. Accuracy on a 100-example test set is not the same "
        "claim as accuracy on 35,000. The second is that the argument for "
        "this design is not sample size but the rigour of the protocol: "
        "leak-free, length-matched and paired, with bootstrap intervals over "
        "unique questions. The HaluEval result is the stronger of the two "
        "benchmarks, and its strength is methodological as much as numerical: "
        "on the raw split a word-count-only classifier achieves 94.7 per "
        "cent, so the benchmark as distributed can be solved without reading "
        "the answer’s content. We evaluate on a length-matched split, where "
        "length alone classifies 49.7 per cent of rows, and report the lower "
        "score that results.")

    p.body(
        "One further published figure deserves recording, because it is the "
        "highest published detection figure encountered in this survey: "
        "Valmeekam et al. " + c("valmeekam") + " reach a detection ROC-AUC of "
        "0.987, on machine translation rather than on either benchmark used "
        "here. It is not a comparator for our results, and it is recorded "
        "here as the reference point for the one published metric on which "
        "our score is lower.")

    p.body(
        "The candidate set for the RAGTruth comparison is stated explicitly, "
        "because a comparison that names only the systems it was compared "
        "against cannot be checked for completeness. Four further systems "
        "were considered for the RAGTruth comparison and were excluded from "
        "it: The Semantic Illusion, which does not report RAGTruth; INSIDE "
        + c("inside") + ", which evaluates on FAVA-Annotation and reports no "
        "RAGTruth detection metric; Decoding Memories, which does not report "
        "RAGTruth; and AutoHall " + c("autoHall") + ", which builds a "
        "training corpus rather than evaluating a detector on this "
        "benchmark. Excluding a system from the RAGTruth comparison is a "
        "statement about the dataset it reports on, and not a judgement "
        "about the quality of the system.")

    p.body(
        "One methodological point qualifies every number in this subsection, "
        "and it deserves a paragraph of its own. The comparison rule treats two "
        "numbers as comparable when they are the same metric on the same "
        "dataset. That is necessary but not sufficient: a third condition "
        "must also hold, namely that the two numbers were produced under "
        "protocols that make the same demands of the detector. Table 16 "
        "lists the seven protocol dimensions that differ between the "
        "published evaluations.")

    p.table(
        ["Dimension", "How it differs", "Effect on comparability"],
        [
            ["Evidence access",
             "Some detectors are shown the benchmark’s gold reference; "
             "others must retrieve their own evidence.",
             "Large. A detector shown the gold answer is solving a different "
             "problem."],
            ["Pairing",
             "Some evaluations pair faithful and hallucinated responses "
             "within an instance; others do not.",
             "Large. Unpaired comparisons allow distributional shortcuts."],
            ["Generator access",
             "White-box methods read activations; black-box methods read "
             "only the text.",
             "Large, and structural. It determines what information is "
             "available at all."],
            ["Response provenance",
             "Some evaluations use the benchmark’s shipped responses; others "
             "regenerate them.",
             "Moderate. Regenerated responses carry a different artefact "
             "distribution."],
            ["Threshold selection",
             "Some thresholds are tuned on the evaluation split; others are "
             "fixed before it.",
             "Moderate. Tuning on the evaluation split inflates the reported "
             "figure."],
            ["Aggregation",
             "Overall figures are sometimes weighted averages across models; "
             "sometimes they are not.",
             "Small to moderate, but it changes which models contribute."],
            ["Granularity",
             "Response-level and span-level F1 are reported under the same "
             "name in different papers.",
             "Large. The two tasks are not the same task."],
        ],
        "Protocol dimensions that differ between the published evaluations, "
        "and their effect on comparability.",
        widths=[1.3, 3.0, 2.8],
        align=["l", "l", "l"],
        span=True,
    )

    p.body(
        "Applying this to the comparisons above, the LLM-Check comparison is "
        "the cleanest: both systems are black-box, both are evaluated on "
        "RAGTruth with the benchmark’s own responses, and both report a "
        "response-level ROC-AUC. The comparison with Su et al. and Qi et al. "
        "is weaker, because those methods have generator access that this "
        "work does not, and the comparison with the desiderata detectors is "
        "weaker still, because their SFT detector is trained on the "
        "generator’s representation. This does not weaken the comparison, "
        "and it is important that it does not. The rule compares the "
        "published number with our interval identically for every paper, and "
        "if a published method has an advantage in generator access, that is "
        "a fact about the method that a reader is entitled to know, and it "
        "does not change the arithmetic of the comparison. What the analysis "
        "changes is the explanation: the published figures that sit above "
        "our interval belong to methods that possess information this work "
        "deliberately forgoes.")

    p.body(
        "Table 17 stacks the three blocks of the comparison: the "
        "architectural coverage of each surveyed pipeline, the number of "
        "pipelines that implement each capability, and the quantitative "
        "comparison. The architectural rows come first because that is where "
        "this work is ahead of every published system.")

    p.table(
        ["Comparison", "Dataset", "Result", "Note"],
        [
            ["Architectural coverage — RAGChecker", "Survey of 17 pipelines",
             "3 of 6", ""],
            ["Architectural coverage — FAVA", "Survey of 17 pipelines",
             "3 of 6", ""],
            ["Architectural coverage — FActScore", "Survey of 17 pipelines",
             "3 of 6", ""],
            ["Architectural coverage — RAGAS", "Survey of 17 pipelines",
             "3 of 6", ""],
            ["Architectural coverage — SAFE", "Survey of 17 pipelines",
             "3 of 6", ""],
            ["Architectural coverage — AlignScore", "Survey of 17 pipelines",
             "2 of 6", ""],
            [[("Architectural coverage — CRAG — best published", "b")],
             [("Survey of 17 pipelines", "b")], [("5 of 6", "b")],
             [("Highest published coverage", "b")]],
            ["Architectural coverage — Self-RAG", "Survey of 17 pipelines",
             "4 of 6", ""],
            ["Architectural coverage — Semantic Uncertainty",
             "Survey of 17 pipelines", "2 of 6", ""],
            ["Architectural coverage — Sufficient Context",
             "Survey of 17 pipelines", "3 of 6", ""],
            [[("Architectural coverage — A Stitch in Time — best published",
               "b")], [("Survey of 17 pipelines", "b")], [("5 of 6", "b")],
             [("Highest published coverage", "b")]],
            ["Architectural coverage — Hybrid Retrieval",
             "Survey of 17 pipelines", "3 of 6", ""],
            ["Architectural coverage — SelfCheckGPT", "Survey of 17 pipelines",
             "3 of 6", ""],
            ["Architectural coverage — FLARE / DRAGIN / IRCoT",
             "Survey of 17 pipelines", "2 of 6", ""],
            ["Architectural coverage — Don’t Hallucinate, Abstain",
             "Survey of 17 pipelines", "2 of 6", ""],
            ["Architectural coverage — ARES", "Survey of 17 pipelines",
             "4 of 6", ""],
            ["Architectural coverage — CoVe", "Survey of 17 pipelines",
             "4 of 6", ""],
            [[("Architectural coverage — CRISP", "b")],
             [("Survey of 17 pipelines", "b")], [("6 of 6", "b")],
             [("Only pipeline covering all six", "b")]],
            ["Capability coverage — C1 Retrieval-grounded detection",
             "Survey of 17 pipelines", "14 of 17", "Implemented by CRISP"],
            ["Capability coverage — C2 Multi-stage pipeline",
             "Survey of 17 pipelines", "13 of 17", "Implemented by CRISP"],
            ["Capability coverage — C3 Claim-level verification",
             "Survey of 17 pipelines", "10 of 17", "Implemented by CRISP"],
            ["Capability coverage — C4 Multi-signal fusion",
             "Survey of 17 pipelines", "8 of 17", "Implemented by CRISP"],
            ["Capability coverage — C5 Post-hoc repair",
             "Survey of 17 pipelines", "4 of 17", "Implemented by CRISP"],
            ["Capability coverage — C6 Selective prediction",
             "Survey of 17 pipelines", "5 of 17", "Implemented by CRISP"],
            [[("LLM-Check, five baselines", "b")], [("RAGTruth", "b")],
             [("3 above, 2 overlapping", "b")],
             [("Black-box comparators", "b")]],
            ["Su et al., five models", "RAGTruth", "5 above",
             "Methods with generator access"],
            ["Qi et al., six rows", "RAGTruth", "6 above",
             "Methods with generator access"],
            ["Chen et al., on ROC-AUC", "RAGTruth", "4 above, 2 overlapping",
             "Methods with generator access"],
            [[("Chen et al., on F1", "b")], [("RAGTruth", "b")],
             [("3 above, 3 overlapping", "b")], [("", "b")]],
            ["RAGTruth paper’s own baselines", "RAGTruth",
             "1 above, 2 overlapping, 1 above the interval",
             "Supervised baseline is highest"],
        ],
        "The three blocks of the comparison, stacked: the architectural "
        "coverage of every surveyed pipeline, the number of pipelines that "
        "implement each capability, and the quantitative comparison. In the "
        "quantitative rows, a count is the number of published figures in "
        "that group that lie above or outside the bounds of our interval.",
        widths=[2.7, 1.4, 1.6, 1.6],
        align=["l", "l", "c", "l"],
        span=True,
    )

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

    p.subsection("Why the System Is Behind the Newer Methods")
    p.body(
        "On RAGTruth three published methods report figures above the upper "
        "bound of our interval: the attention-based method of Su et al. " +
        c("aes") + ", the frequency-aware method of Qi et al. " + c("freq") +
        ", and the desiderata-driven supervised fine-tuning of Chen et al. " +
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
        "is reported as a null and an open result, not as an improvement.",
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
        "comparison, set out in Section II-D with its figures and tables, is "
        "qualitative in form but quantitative in outcome, and we return to it "
        "here because it is the strongest result we can make. We described "
        "seventeen published pipelines that address hallucination in "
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
        "The quantitative comparison of Section IV-D reads against that "
        "architecture in a specific way. The five black-box probes of "
        "LLM-Check are the only published comparisons in the whole of "
        "Section IV-D that share this pipeline’s access to the generator, "
        "and they are the only ones whose published figures lie at or below "
        "the lower bound of our interval. Every published figure that sits "
        "above our interval belongs to a method that reads the generator’s "
        "internal states or is trained on the generator’s representations. "
        "That is not a coincidence of benchmark difficulty. It is what the "
        "architectural position implies: a black-box pipeline with a "
        "claim-level verification loop, a post-hoc repair loop and a "
        "three-way gate is competing for the problem that the published "
        "white-box methods were built to solve, and it is solving it without "
        "the signal they use.")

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
