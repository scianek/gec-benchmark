# gec-benchmark

Benchmarks `gec-tagger` checkpoints across M2 corpora. Each checkpoint's
inference thresholds are tuned on one corpus, then scored with `gec-scorer`
for precision, recall and F0.5 and timed for throughput, with F0.5 plotted
against speed.

## Install

Requires Python 3.10+.

Install with pip, or add it as a dependency:

```bash
pip install git+https://github.com/scianek/gec-benchmark.git
uv add git+https://github.com/scianek/gec-benchmark.git
```

From a local checkout, `uv sync` installs the package and dependencies
together. `gec-scorer` and `gec-tagger` are editable dependencies from
`../gec-scorer` and `../gec-tagger`, so clone all three side by side.

## Command line

`gec-benchmark` has two subcommands, run in order: `tune`, then `benchmark`.
The same commands are available as `python -m gec_benchmark`.

| Option | Applies to | Description |
| --- | --- | --- |
| `--checkpoints` | both | Directory containing one run per checkpoint. Required. |
| `--output` | both | Results directory (default `results`). |
| `--batch-size` | both | Inference batch size (default `128`). |
| `--tuning-data` | tune | Corpus to tune on, as `NAME GOLD_M2 METRIC`. Required. |
| `--retune` | tune | Ignore stored thresholds in `<output>/tuning.json`. |
| `--data` | benchmark | Corpus to score, as `NAME GOLD_M2 METRIC`; repeatable. Required. |
| `--cache` | benchmark | Directory for cached corrections (default `cache/hypotheses`). |
| `--force` | benchmark | Ignore cached corrections. |

Corpora are passed as `NAME GOLD_M2 METRIC`:

- `NAME` is a unique label (`[A-Za-z0-9][A-Za-z0-9_-]*`) used in tables, CSV
  fields, cache files and plots.
- `GOLD_M2` is the gold M2 file.
- `METRIC` is `errant` or `m2` (MaxMatch).

Checkpoints are run directories containing `model.safetensors`,
`pytorch_model.bin`, `model.onnx` or `model_int8.onnx`; runs without weights
are skipped.

## Tune

Grid-search each checkpoint's `keep_confidence` and `min_error_prob` on one
corpus:

```bash
gec-benchmark tune \
  --checkpoints ../gec-tagger/runs \
  --tuning-data bea ../data/wi+locness/m2/ABCN.dev.gold.bea19.m2 errant
```

Tuning uses a 7 x 7 grid (0.0 to 0.6 in 0.1 steps for both thresholds,
49 trials), maximizing F0.5. Results are written to
`<output>/tuning.json` after each checkpoint, so an interrupted run keeps
the finished checkpoints.
Already-tuned checkpoints are skipped unless `--retune` is passed or the tuning
corpus changes.

## Benchmark

Score one or more corpora by repeating `--data`:

```bash
gec-benchmark benchmark \
  --checkpoints ../gec-tagger/runs \
  --data bea ../data/wi+locness/m2/ABCN.dev.gold.bea19.m2 errant \
  --data conll ../data/conll14st-test-data/noalt/official-2014.combined.m2 m2
```

Every checkpoint must have an entry in `<output>/tuning.json`. Corrections are
cached per checkpoint, corpus and threshold pair under `--cache`; `--force`
ignores the cache.

Throughput (word tokens per second) is measured on the first `--data` corpus
at `--batch-size`. Timing covers only the correction passes (GPU-synchronized,
excluding model loading, an 8-sentence warmup and scoring). Cached runs keep
their recorded speed and are retimed once if the record is missing or from a
different `--batch-size`.

When the tuning corpus is also passed to `--data`, its F0.5 is marked as
tuned in-sample in `results.md`.

## Metrics

For the shared tasks, the examples above score BEA-2019 dev with `errant`
and CoNLL-2014 with `m2`.
ERRANT re-extracts reference edits from the target sentences, matching
published BEA-2019 numbers and `gec-tagger eval`. M2 source
sentences are passed pretokenized with the default five correction passes.

## Output

Written to `<output>/`:

- `results.md` and `results.csv` store throughput, precision, recall and F0.5
  per corpus, tuned thresholds and the tuning score. The Markdown table uses
  percent and the CSV uses fractions.
- `pareto-<name>.png` plots F0.5 against log-scale throughput per corpus,
  with all checkpoints labelled and the Pareto frontier marked.

The table and Pareto frontier are also printed to the terminal.

## Tests

```bash
uv run pytest
```

The unit tests need no data and write their fixtures to temporary directories.

## License

Released under the MIT license. See [LICENSE](LICENSE).
