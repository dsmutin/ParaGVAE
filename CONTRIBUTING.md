# Contributing to paragvae

All development follows this guide. Project rules require it (`follow-contributing`).

English is required for every public function, class, module, CLI flag, data file, and user-facing document. Other languages or missing documentation are not allowed.

## Architecture

```
src/paragvae/          the tool
  models/              encoders, heads, SSL, leakage, line-graph flip, binning candidates
  ds/                  error analysis (loading and the tables/charts it writes)
  cli, baseline, graphs, train, study
tests/                 mandatory vs optional pytest
examples/toy/          end-to-end CLI run on an in-process MetaMetro bench
examples/DS/           thin entry points; the analysis code is src/paragvae/ds
scripts/               MetaMetro pin and install helper (`ci_install_metametro.sh`)
cite/                  BibTeX for integrated third-party tools
agents/                portable rules and skills (any IDE)
```

New methods and new analysis code go under `src/paragvae/models/` or `src/paragvae/ds/`. Do not add a second package tree or a sibling checkout for a method that belongs in this tool. Hypothesis and registry result tables live in one place, `benchmark/<hypothesis>/` and `benchmark/registry/`. Do not duplicate result CSVs under `research/` or start another results tree beside `src/`.

CLI (`paragvae.cli`) calls `paragvae.baseline.run_pipeline`, which trains one arm on a built MetaMetro bench or a CGT directory, clusters the embedding, and returns `{status, ok, input_path, ...}` with the clusters and, when the bench has gold, `metrics` (see the README). `run_pipeline` without an input raises `ValueError`.

Contracts, test data, and integrative testing are on the [GitHub wiki](https://github.com/dsmutin/ParaGVAE/wiki). There is no `wiki/` tree in this repository.

Keep the documented `run_pipeline` return keys until you change the contract on the [wiki Contracts page](https://github.com/dsmutin/ParaGVAE/wiki/Contracts) and the tests together.

## Testing architecture

| Kind | Marker | Command | When |
|------|--------|---------|------|
| Required | `mandatory` | `pytest -m mandatory` | every commit; GitHub Action `required-tests` |
| Optional | `optional` | `pytest` (all) | release or workflow_dispatch; Action `full-tests` |
| Examples | — | `python examples/toy/run.py` | full CI; after features that touch the CLI |
| Vignettes | — | any `vignettes/` or extra `examples/*` | full CI when those files exist |

Do not mark a contract test `optional`. Optional tests are slow, extra, or nice-to-have.

After **any new feature**, run the **mandatory** suite (and toy if the CLI changed) before you stop.

## Feature checklist (`todo.md`)

Track work in `todo.md` (checkboxes). One line per feature or fix. Check it off only when mandatory tests pass. This is a **feature list**, not a `/do` analysis graph.

## Versioning

Edit **only** `VERSION`. Everything else reads it.

Starting value: `0.0.1`.

| Change | Bump |
|--------|------|
| New feature | **minor** (`0.0.1` → `0.1.0`) |
| Fix or update of an existing feature | **patch** (`0.1.0` → `0.1.1`) |
| Release | **major** (`0.1.1` → `1.0.0`) |

## Install (conda only)

```bash
conda env create -f environment.yml
conda activate paragvae
bash scripts/ci_install_metametro.sh
pip install -e . --no-deps
```

`scripts/ci_install_metametro.sh` is the single source of truth for the MetaMetro `PIN` tag and installs it into the active environment (locally and in CI). You may substitute `pip install -e /path/to/MetaMetro --no-deps` for a local checkout at or above `PIN`.

## GitHub

Never `git push` unless the human explicitly asks. CI runs on GitHub after they push.

## Benchmarks

Do not add a new benchmark dataset in this repository — add it in MetaMetro (`metametro benchbuild`) and open a pull request there. Completion graphs are MetaMetro bench directories; `benchmark/<hypothesis>/` and `benchmark/registry/` store ParaGVAE's own evaluation tables and charts.

Do not hard-code a machine path. Prebuilt bundles use `VAEGBIN_DATA` and `VAEGBIN_GOLD_<NAME>`. If a bundle path is missing, stop. Gold is required only when `amber` is `true`; `auto` (the default) skips AMBER with one warning per graph when gold is unset (`run_arm` and, for the configured suite, `load_graphs`), and `false` disables it. If a graph has fewer than two usable evaluation labels (`>= 0`), `run_arm` warns once and returns `status=no_labels` with NaN ARI and F1 instead of writing 0.

Do not mock a benchmark graph, a taxonomy label, or a metric. The in-process MetaMetro bubble used by the test suite is a fixture, not a benchmark. A graph that exists only inside a test file stays there.

Do not copy an evaluation target into graph features or colours. The simulated taxon id is a score label.

## MetaMetro tensor

MetaMetro (`>= PIN`, currently `v0.30.8` in `scripts/ci_install_metametro.sh`) is a required dependency of this environment and of `pytest -m mandatory`. Mandatory tests that depend on MetaMetro are never skipped when it is absent — they fail with `ImportError`. For a local run, install it with `bash scripts/ci_install_metametro.sh` (or `pip install -e /path/to/MetaMetro --no-deps`, see the README Install section). Do not hard-code a path to its checkout in source, tests, configs, or examples.

Train and score on a MetaMetro coloured graph tensor (`Cgt`). Do not keep a second graph schema, and do not hand-build the CSR, features, or colours that MetaMetro already writes. If the input is still an assembly, CFA, or CDBG, call MetaMetro to produce the tensor, then train on that object.

`paragvae.metametro_path.ensure_metametro` fails when the package is missing or is older than that pin. A newer version is accepted. A hypothesis run records the installed package as `metametro_version` and that pin as `metametro_pin` in `benchmark/<hypothesis>/provenance.txt`. `research/run_registry.py` writes the same fields to `benchmark/registry/provenance.txt` when it computes new ok rows, and records per-row `paragvae_commit`, `dirty`, MetaMetro version/commit, and a timestamp in `benchmark/registry/row_provenance.csv`. A resumed run does not rewrite provenance for rows it did not compute. `phage_x10` must be a built bench; pass `--bench-root` or set `PARAGVAE_BENCH_ROOT` to a MetaMetro checkout that contains it rather than silently using an empty install path. `--bench-root` wins over `config['bench_root']` and over `PARAGVAE_BENCH_ROOT`. `dirty` is computed once at the start of the run from code paths only (`src`, `research/**/*.py`, `examples/**/*.py`, `configs`, `scripts`, `tests`, `pyproject.toml`, `VERSION`; run outputs such as `research/*/results.csv` and `examples/DS/*/summary.json` do not count); a git error is recorded as `unknown`. A missing registry row is allowed only for a clearly contract-only bench (`status: contract`, a `contract/` directory, and no `cfa/`, `cdbg/`, or `cgt/`; `identity.sha256` is written by MetaMetro into every contract bench and does not make it built). `paragvae.ds.analyze` writes them to `examples/DS/<name>/provenance.txt` for an error-analysis run. All three use `paragvae.run_record.write_run_provenance`, which records `metametro_version` from `installed_metametro_version` (the live `metametro.__version__`), `metametro_pin`, `metametro_commit` (from package metadata or the checkout; `unknown` if it cannot be determined), and `paragvae_commit`. `training_arrays` is the reader that turns one validated tensor into the arrays the GCN consumes.

## Colourings

Do not add a new colouring method in this repository. Add it in MetaMetro and open a pull request there.

Do not mock a colouring. Any arm specifies its colourings via `Arm.colourings` (default `cgt_colors` uses `("composition_kmeans",)`), resolved dynamically against MetaMetro's colouring registry (`registered_names()` / `colouring_namespace()`) and loaded via `load_bench_cgt(bench_dir, namespaces=...)`. `composition_colors` is a MetaMetro k-means helper used only on non-bench graphs (`mock_cgt` and VAEGbin bundles) under the explicit local variant names `kmeans_raw` / `composition_kmeans_local`. On a MetaMetro bench, an unknown colouring, missing layer, empty layer (zero painted nodes), or local k-means request raises `ValueError`; it never falls back to k-means.

Check that every selected colouring exists and paints at least one node on the bench before training. If a selected layer is missing or empty, stop.

`run_arm` records both `colouring_set` and `coloring_source` on every row, and `research/run_hypothesis.py` writes `colourings.yaml` next to `results.csv` using the 8-field `colourings_used` schema shared with `metaMalevich`:

| Value | Meaning |
|---|---|
| `none` | The arm does not use colours |
| `<name>` or `<a+b>` | Stored MetaMetro colouring(s) loaded from the bench (e.g. `composition_kmeans`, `composition_kmeans+decaying`) |
| `kmeans_raw` / `composition_kmeans_local` | Explicit local k-means on non-bench graphs (`mock_cgt`, VAEGbin bundles) |

Use `load_bench_cgt(..., namespaces=...)` to keep the layers an arm needs, after checking those namespaces exist on the graph. Gold labels for a MetaMetro bench come from `load_bench_gold` / `load_bench_gold_cgt` under `ground_truth/` (row-wise argmax of the gold colour matrix, or `-1` if the row is empty). Do not read a gold namespace (`taxon`, or `transport_type`/`route` on Saint Petersburg, or `type`/`name` on Roxel) as a colour, and do not fall back to `colors.tsv`. Geometric examples use `load_bench_states` plus those gold helpers, as in `paragvae.ds.load.load_geometric`.

## Evaluation taxids

On a simulated metagenome the scored id is the `tax_id` of the `sim` row in the accession table. That table is written before read generation.

Do not replace it with Kraken, Kaiju, CheckM, a k-means colour, or a mock label. Do not copy it into node features, edge features, edge weights, or node/edge colours of the graph passed to the GCN. A training loss that consumes that id is the same leak. The id is an evaluation vector only.

`paragvae.provenance_checks` enforces both checks. A benchmark that cannot name the pre-generation table stops.

## Citations

Add a `.bib` entry in `cite/` only for tools this package actually integrates. Do not invent papers.
