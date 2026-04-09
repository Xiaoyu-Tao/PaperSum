# ScholarSum

ScholarSum is a student-teacher framework for scientific paper summarization. The release in this repository includes the ScholarSum pipeline, a minimal in-house knowledge-graph reasoning module for Student-side grounding, and an optional Teacher-side reference retrieval stage based on a persistent embedding index built from paper titles and abstracts.

## Setup

```bash
conda env create -f environment.yml
conda activate scholarsum
pip install -e .
```

Fill in the placeholders in `.env` before running the code.

To run the evaluation script with automatic metrics, install the optional evaluation dependencies:

```bash
pip install -e .[eval]
```

## Build the Teacher Reference Index

If you want Teacher-side kNN reference retrieval, first prepare a JSON or JSONL corpus containing `title` and `abstract` fields, then build the index:

```bash
python scripts/build_reference_index.py \
  --reference-corpus path/to/reference_corpus.jsonl \
  --index-dir outputs/reference_index \
  --sample-ratio 0.3 \
  --sample-seed 42
```

`--sample-ratio` is optional. When it is smaller than `1.0`, ScholarSum samples that fraction of the corpus before building the index.

## Run ScholarSum

Prepare the source paper as a text file and run:

```bash
python scripts/run_scholarsum.py \
  --input-file path/to/paper.txt \
  --output-file outputs/summary.txt \
  --working-dir outputs/workdir \
  --paper-id paper-001 \
  --title "Paper Title" \
  --reference-index-dir outputs/reference_index
```

If you do not already have an index, you can pass `--reference-corpus` instead. ScholarSum will build or reuse an index automatically, and it will exclude the current paper by `paper_id` and `title` during retrieval when those fields are available.

You can also ask the single-paper pipeline to sample only part of the reference corpus before indexing:

```bash
python scripts/run_scholarsum.py \
  --input-file path/to/paper.txt \
  --output-file outputs/summary.txt \
  --paper-id paper-001 \
  --title "Paper Title" \
  --reference-corpus path/to/reference_corpus.jsonl \
  --reference-split-ratio 0.3 \
  --reference-split-seed 42
```

## Evaluate on `scientific_papers`

```bash
python scripts/evaluate_scientific_papers.py \
  --subset pubmed \
  --limit 10 \
  --output-file outputs/pubmed_predictions.jsonl \
  --workdir-root outputs/pubmed_runs \
  --reference-split-ratio 0.3 \
  --reference-split-seed 42 \
  --compute-metrics
```

When `--reference-corpus` and `--reference-index-dir` are both omitted, the evaluation script automatically splits the selected `scientific_papers` split into a 30% reference pool and a 70% evaluation pool using the provided seed. During retrieval, the current paper is excluded again by `paper_id` and `title` to avoid leakage.
