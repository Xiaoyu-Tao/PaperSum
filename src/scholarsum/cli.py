from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .config import ScholarSumSettings
from .pipeline import ScholarSumPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the ScholarSum open-source pipeline.")
    parser.add_argument("--input-file", required=True, help="Path to the source paper text file.")
    parser.add_argument("--output-file", help="Optional path to write the final summary.")
    parser.add_argument("--metadata-file", help="Optional path to write run metadata as JSON.")
    parser.add_argument("--working-dir", default="workdir", help="Working directory for KG reasoning artifacts.")
    parser.add_argument("--paper-id", default="", help="Optional paper identifier used to exclude self-matches in retrieval.")
    parser.add_argument("--title", default="", help="Optional paper title used for retrieval.")
    parser.add_argument(
        "--reference-corpus",
        help="Optional JSON/JSONL corpus used to build or refresh the Teacher reference index.",
    )
    parser.add_argument(
        "--reference-index-dir",
        help="Optional directory of a prebuilt Teacher reference index.",
    )
    parser.add_argument("--keyword-strategy", default="query3", help="query1/query2/query3/adaptive.")
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument("--major-threshold", type=float, default=0.60)
    parser.add_argument("--minor-threshold", type=float, default=0.85)
    parser.add_argument(
        "--reference-split-ratio",
        type=float,
        default=1.0,
        help="Optional ratio in (0,1] used when automatically sampling a reference subset from --reference-corpus.",
    )
    parser.add_argument(
        "--reference-split-seed",
        type=int,
        default=42,
        help="Random seed used with --reference-split-ratio.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    settings = ScholarSumSettings.from_env(working_dir=args.working_dir)
    settings.keyword_strategy = args.keyword_strategy
    settings.max_iterations = args.max_iterations
    settings.major_revision_threshold = args.major_threshold
    settings.minor_revision_threshold = args.minor_threshold
    settings.reference_sample_ratio = args.reference_split_ratio
    settings.reference_sample_seed = args.reference_split_seed

    document = Path(args.input_file).read_text(encoding="utf-8")
    pipeline = ScholarSumPipeline(settings)
    result = pipeline.summarize(
        document,
        paper_id=args.paper_id,
        title=args.title,
        reference_corpus_path=args.reference_corpus,
        reference_index_dir=args.reference_index_dir,
    )

    if args.output_file:
        Path(args.output_file).write_text(result.summary, encoding="utf-8")
    else:
        print(result.summary)

    if args.metadata_file:
        Path(args.metadata_file).write_text(
            json.dumps(asdict(result), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
