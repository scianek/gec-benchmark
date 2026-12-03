# gec-benchmark

Benchmarks GEC tagger checkpoints on BEA-2019 and CoNLL-2014 with the metrics
the corpora are officially scored with, and plots the F0.5 Pareto frontier.

Every path is passed on the command line: there are no default datasets,
checkpoint directories, output directories or caches. The code lives in the
`gec_benchmark` package, split into corpus handling, checkpoint discovery,
threshold tuning, inference caching and reporting.

## Install

```bash
uv sync
```

## Tune

Grid search each checkpoint's `keep_confidence` and `min_error_prob` on one
dataset:

```bash
uv run gec-benchmark tune \
  --checkpoints ../gec-tagger/runs \
  --bea ../data/wi+locness/m2/ABCN.dev.gold.bea19.m2 \
  --conll ../data/conll14st-test-data/noalt/official-2014.combined.m2 \
  --output results \
  --tune-on bea
```

`--bea` is the BEA-2019 dev M2 file and `--conll` the CoNLL-2014 M2 file; both
are required because both are benchmarked. A checkpoint is a run directory
holding model weights; runs without any are skipped.

Tuning uses a 7 x 7 grid (0.0 to 0.6 in 0.1 steps for both thresholds,
49 trials), maximizing F0.5 under the tuning dataset's metric. Winners are
written to `<output>/tuning.json` after every checkpoint, so an interrupted
tune keeps its finished work. `--retune` ignores stored thresholds and tunes
everything again; `--tune-on conll` switches the tuning dataset.

## Benchmark

```bash
uv run gec-benchmark benchmark \
  --checkpoints ../gec-tagger/runs \
  --bea ../data/wi+locness/m2/ABCN.dev.gold.bea19.m2 \
  --conll ../data/conll14st-test-data/noalt/official-2014.combined.m2 \
  --output results \
  --cache cache/hypotheses
```

This reads `<output>/tuning.json` and refuses to run when a checkpoint has no
stored thresholds, so reported numbers always come from tuned parameters.
Corrections are cached per checkpoint, dataset and threshold pair under
`--cache`, so a rerun only performs missing inference; `--force` ignores the
cache.

## Metrics

| Dataset | Metric |
| --- | --- |
| BEA-2019 | ERRANT |
| CoNLL-2014 | MaxMatch (M2) |

The M2 source sentences are passed to the tagger pretokenized, with five
correction passes. Scores on the dataset used for tuning are tuned in-sample.
Both subcommands accept `--batch-size` (default 128).

## Output

`<output>/results.md` and `<output>/results.csv` hold precision, recall and
F0.5 for both datasets, the tuned thresholds and the tuning score; the CSV
stores fractions. `<output>/pareto.png` plots BEA-2019 F0.5 against CoNLL-2014
F0.5, and the frontier holds the checkpoints no other checkpoint beats on both
scores.
