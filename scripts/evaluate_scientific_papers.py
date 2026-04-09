from __future__ import annotations

import argparse
import json
from pathlib import Path

from scholarsum.config import ScholarSumSettings
from scholarsum.pipeline import ScholarSumPipeline
from scholarsum.reference_corpus import ReferenceCorpusRecord, split_indices, write_reference_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate ScholarSum on the Hugging Face scientific_papers dataset.")
    parser.add_argument("--subset", choices=["arxiv", "pubmed"], required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--workdir-root", default="runs")
    parser.add_argument(
        "--reference-corpus",
        help="Optional JSON/JSONL corpus used to build or refresh the Teacher reference index.",
    )
    parser.add_argument("--reference-index-dir", help="Optional directory of a prebuilt Teacher reference index.")
    parser.add_argument(
        "--reference-split-ratio",
        type=float,
        default=0.30,
        help="When no external reference corpus or index is provided, sample this ratio of the dataset as the Teacher reference pool.",
    )
    parser.add_argument(
        "--reference-split-seed",
        type=int,
        default=42,
        help="Random seed used for the automatic reference split.",
    )
    parser.add_argument("--keyword-strategy", default="query3")
    parser.add_argument("--compute-metrics", action="store_true")
    return parser


def compute_metrics(prediction: str, reference: str) -> dict[str, float]:
    metrics: dict[str, float] = {}

    try:
        from rouge import Rouge

        rouge = Rouge()
        scores = rouge.get_scores(prediction, reference)[0]
        metrics["rouge_1_f"] = scores["rouge-1"]["f"]
        metrics["rouge_2_f"] = scores["rouge-2"]["f"]
        metrics["rouge_l_f"] = scores["rouge-l"]["f"]
    except Exception:
        pass

    try:
        from nltk.translate.meteor_score import meteor_score

        metrics["meteor"] = meteor_score([reference.split()], prediction.split())
    except Exception:
        pass

    try:
        import bert_score

        _, _, f1 = bert_score.score([prediction], [reference], lang="en", verbose=False)
        metrics["bertscore_f1"] = f1.mean().item()
    except Exception:
        pass

    return metrics


def _prepare_automatic_reference_split(
    samples: list[dict],
    *,
    sample_ratio: float,
    sample_seed: int,
) -> tuple[list[ReferenceCorpusRecord], list[tuple[int, dict]]]:
    reference_indices, evaluation_indices = split_indices(len(samples), sample_ratio, sample_seed)
    reference_records = [
        ReferenceCorpusRecord(
            paper_id=_sample_paper_id(samples[index], index),
            title=str(samples[index].get("title", "")).strip(),
            abstract=str(samples[index].get("abstract", "")).strip(),
        )
        for index in reference_indices
        if str(samples[index].get("abstract", "")).strip()
    ]
    evaluation_samples = [(index, samples[index]) for index in evaluation_indices]
    return reference_records, evaluation_samples


def _sample_paper_id(sample: dict, fallback_index: int) -> str:
    for key in ("paper_id", "article_id", "id"):
        value = sample.get(key)
        if value:
            return str(value)
    title = str(sample.get("title", "")).strip()
    if title:
        return f"title::{title}"
    return f"sample::{fallback_index}"


def _ratio_tag(sample_ratio: float) -> str:
    return f"{sample_ratio:.3f}".rstrip("0").rstrip(".").replace(".", "p")


def main() -> None:
    args = build_parser().parse_args()

    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise SystemExit("datasets is required for evaluation. Install the optional evaluation dependencies.") from exc

    dataset = load_dataset("scientific_papers", args.subset, split=args.split, trust_remote_code=True)
    samples = list(dataset)
    records = []
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    reference_corpus_path = args.reference_corpus
    reference_index_dir = args.reference_index_dir
    auto_reference_split = reference_corpus_path is None and reference_index_dir is None

    if auto_reference_split:
        reference_records, evaluation_samples = _prepare_automatic_reference_split(
            samples,
            sample_ratio=args.reference_split_ratio,
            sample_seed=args.reference_split_seed,
        )
        if reference_records:
            reference_corpus_path = write_reference_records(
                reference_records,
                Path(args.workdir_root)
                / "reference_corpora"
                / f"{args.subset}_{args.split}_r{_ratio_tag(args.reference_split_ratio)}_s{args.reference_split_seed}.jsonl",
            )
        else:
            reference_corpus_path = None
    else:
        evaluation_samples = list(enumerate(samples))

    for evaluated_count, (index, sample) in enumerate(evaluation_samples):
        if evaluated_count >= args.limit:
            break

        working_dir = Path(args.workdir_root) / f"{args.subset}_{index:05d}"
        settings = ScholarSumSettings.from_env(working_dir=working_dir)
        settings.keyword_strategy = args.keyword_strategy
        settings.reference_sample_ratio = 1.0 if auto_reference_split or reference_index_dir else args.reference_split_ratio
        settings.reference_sample_seed = args.reference_split_seed

        pipeline = ScholarSumPipeline(settings)
        paper_id = _sample_paper_id(sample, index)
        title = sample.get("title", "")
        article = sample["article"]
        reference = sample["abstract"]
        result = pipeline.summarize(
            article,
            paper_id=paper_id,
            title=title,
            reference_corpus_path=reference_corpus_path,
            reference_index_dir=reference_index_dir,
        )

        row = {
            "index": index,
            "paper_id": paper_id,
            "title": title,
            "prediction": result.summary,
            "reference": reference,
            "accepted": result.accepted,
            "iterations": result.iterations,
            "teacher_scores": result.teacher_scores,
            "feedback_history": result.feedback_history,
            "retrieval_queries": result.retrieval_queries,
            "reference_corpus_path": str(reference_corpus_path) if reference_corpus_path else None,
            "reference_index_dir": str(reference_index_dir) if reference_index_dir else None,
        }
        if args.compute_metrics:
            row["metrics"] = compute_metrics(result.summary, reference)
        records.append(row)

    with output_path.open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
