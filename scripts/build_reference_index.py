from __future__ import annotations

import argparse

from scholarsum.config import ScholarSumSettings
from scholarsum.llm import OpenAICompatClient
from scholarsum.reference_retrieval import ReferenceRetriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a persistent Teacher reference index for ScholarSum.")
    parser.add_argument("--reference-corpus", required=True, help="Path to a JSON or JSONL reference corpus.")
    parser.add_argument(
        "--index-dir",
        help="Directory where the built index will be stored. Defaults to <corpus_stem>_index next to the corpus.",
    )
    parser.add_argument(
        "--sample-ratio",
        type=float,
        default=1.0,
        help="Optional ratio in (0,1] used to sample a reference subset before indexing.",
    )
    parser.add_argument("--sample-seed", type=int, default=42, help="Random seed used with --sample-ratio.")
    parser.add_argument("--force", action="store_true", help="Rebuild the index even if it already exists.")
    parser.add_argument("--working-dir", default="workdir", help="Working directory used to load ScholarSum settings.")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    settings = ScholarSumSettings.from_env(working_dir=args.working_dir)
    llm_client = OpenAICompatClient(settings.model)
    retriever = ReferenceRetriever(
        llm_client,
        embedding_model=settings.model.embedding_model,
        batch_size=settings.reference_index_batch_size,
    )
    index_dir = retriever.build_index(
        args.reference_corpus,
        index_dir=args.index_dir,
        force=args.force,
        sample_ratio=None if args.sample_ratio >= 1.0 else args.sample_ratio,
        sample_seed=args.sample_seed,
    )
    print(index_dir)


if __name__ == "__main__":
    main()
