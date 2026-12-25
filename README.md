# ParaGVAE <img src="ParaGVAE.png" align="right" width="150" alt="ParaGVAE logo">

Graph convolutional binning on MetaMetro coloured graph tensors.

[![version](https://img.shields.io/badge/dynamic/yaml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fdsmutin%2FParaGVAE%2Fmain%2FVERSION&query=%24&label=version&color=blue)](VERSION)
[![required tests](https://img.shields.io/github/actions/workflow/status/dsmutin/ParaGVAE/required-tests.yml?branch=main&label=required%20tests)](https://github.com/dsmutin/ParaGVAE/actions/workflows/required-tests.yml)
[![full tests](https://img.shields.io/github/actions/workflow/status/dsmutin/ParaGVAE/full-tests.yml?branch=main&label=full%20tests)](https://github.com/dsmutin/ParaGVAE/actions/workflows/full-tests.yml)
[![license](https://img.shields.io/github/license/dsmutin/ParaGVAE)](LICENSE)

ParaGVAE asks which modelling choices improve metagenomic binning on a MetaMetro coloured graph tensor (CGT). It trains a graph convolutional network on that sparse tensor, clusters the embedding into bins, and scores the bins. Each check changes one factor: feature source, loss, colour channels, graph type, local graph statistics, or the clusterer.

Documentation of the checks lives on the [wiki](https://github.com/dsmutin/ParaGVAE/wiki).

## How it works

1. Load an assembly as a CGT. Topology stays a SciPy CSR matrix (`indptr`, `indices`). Node features are a frozen VAE latent or raw k-mer and depth. Discrete colours, when that arm asks for them, are extra `uint8` channels. Genome labels are used only to choose `k` and to score; they are not features and they do not enter the loss.
2. Train a 2-layer GCN in `cpp/gcn_train`. One fifth of the undirected edges are held out and removed from the propagation operator. Training stops early (learning rate 0.05, at most 60 epochs, patience 8, from `configs/datasets.yaml`).
3. Cluster the embedding. The default is k-means. The clustering check also runs average-linkage agglomerative clustering. `k` is the number of ground-truth genomes and is the same for every arm of a check.
4. Score contig F1 and adjusted Rand index. A separate stage writes AMBER `f1_score_seq` (`amber_f1`) on the same bins when gold is available. The external VAMB package is not rerun in the six-hypothesis grid (a NumPy port of VAMB's iterative medoid clusterer is implemented in `paragvae.models.cluster_methods.cluster_vamb`, available via `--clustering vamb` and evaluated in `benchmark/registry/`).

```text
configs/datasets.yaml
        → CGT (CSR; colours in uint8)
        → cpp/gcn_train
        → k-means, or average linkage when that arm says so
        → benchmark/<hypothesis>/{results.csv,summary.csv,f1.html}
```

## Install

Conda is the supported install. MetaMetro is a required dependency that is not on conda, so install it into the environment right after creating it (without MetaMetro, `pytest -m mandatory` fails):

```bash
conda env create -f environment.yml
conda activate paragvae
bash scripts/ci_install_metametro.sh
pip install -e . --no-deps
```

`scripts/ci_install_metametro.sh` installs the pinned MetaMetro tag (`PIN`) in editable mode; it is used both locally and in GitHub Actions. If you already have a local MetaMetro checkout at or above `PIN`, install it with `pip install -e /path/to/MetaMetro --no-deps` instead.

`environment.yml` sets `PYTHONPATH=src` and pins Python 3.12. ParaGVAE is supported from a repository checkout (`pip install -e . --no-deps`), because `cpp/`, `configs/`, and `scripts/` are resolved relative to the checkout root; `recipe/meta.yaml` reflects this checkout-based layout and the same conda runtime packages (with `metametro` installed separately from git). The editable install puts the `paragvae` CLI on `PATH`. The C++ trainer (`cpp/gcn_train.cpp`, used by the six-hypothesis grid) is compiled on first use; other encoders (CLI arms, `research/run_registry.py`, `heads`, `ssl`, `models/arch.py`, `models/sota.py`) are pure NumPy and do not need it.

## Usage

One hypothesis (seeds 0 and 1):

```bash
python research/run_hypothesis.py feature_source
```

All six:

```bash
python research/run_all.py
```

| Folder | Question |
|--------|----------|
| `research/feature_source` | Frozen VAE latent versus raw k-mer and depth |
| `research/loss` | Edge BCE, marker push, or InfoNCE |
| `research/coloring` | Uncoloured versus arbitrary MetaMetro colouring sets (`--colourings` / `colourings.yaml`) |
| `research/graph_type` | Assembly edges versus feature kNN |
| `research/multiscale` | Degree and local clustering, or the latent alone |
| `research/clustering` | k-means versus average-linkage |

Paths, the score definition, and the recorded means are in [docs/reproduction.md](docs/reproduction.md), [docs/metametro.md](docs/metametro.md), and [docs/findings.md](docs/findings.md). Charts are under `benchmark/`.

`paragvae --version` prints the `VERSION` file. Hypothesis runs are the scripts above.

### Dynamic colouring sets and `colourings.yaml`

For the `coloring` hypothesis, any set of colourings registered in MetaMetro (including variants registered dynamically at runtime via `metametro.bench.colourings.register`) can be selected from the CLI or `config["colourings"]` without editing ParaGVAE code:

```bash
python research/run_hypothesis.py coloring \
    --colourings composition_kmeans \
    --colourings composition_kmeans+decaying
```

- **Syntax:** `--colourings` is repeatable; each value is a colouring name, a MetaMetro namespace, or a `+`/`,`-separated combination (an `uncoloured` baseline arm is prepended unless `none` is listed). In YAML config, `colourings:` may be either a list of such strings/lists or a mapping `{arm_name: [colouring_name, ...]}` (empty list = uncoloured).
- **No silent fallback:** On a MetaMetro bench, layers are loaded via `load_bench_cgt(bench_dir, namespaces=...)`. An unknown colouring name, a missing layer, an empty layer (zero painted nodes), or a local k-means name (`composition_kmeans_local` / `kmeans_raw`) raises `ValueError`. (`as_built` loads all colour layers already on the graph as one combined matrix and checks that the combined matrix has painted nodes rather than rejecting an individual unused layer separately.) Arbitrary MetaMetro colourings require MetaMetro bench graphs (non-bench graphs such as `metametro_bubble` or VAEGbin bundles only support `uncoloured` or explicit local k-means `kmeans_raw` / `composition_kmeans_local`).
- **Results and metadata:** `results.csv` records both `colouring_set` and `coloring_source` on every row. Next to `results.csv`, `research/run_hypothesis.py` writes `colourings.yaml` (referenced by `colourings_file: colourings.yaml` in `provenance.txt`) with keys `hypothesis`, `colourings_used`, `arms`, `datasets` (per-dataset `origin` and per-arm metadata so mixed bench/non-bench runs never contradict `results.csv`), and `dataset_origins`.
- **`colourings_used` entry schema** (aligned with `metaMalevich`):
  - `name`: registered MetaMetro colouring name (or explicit local k-means variant).
  - `namespace`: colour-dictionary namespace (`null` for `as_built`).
  - `variant`: colouring variant name.
  - `method`: human-readable description of how the colours were produced.
  - `parameters`: build parameters read from the bench `manifest.yaml` (or defaults).
  - `source`: `{"tool": "metametro", "version", "commit"}` for MetaMetro benches, or `{"tool": "paragvae", "module": "paragvae.graphs.composition_colors"}` for explicit local k-means on non-bench graphs.
  - `status`: `"applied"` (or `"skipped"` when describing an unapplied requested colouring via `describe_colourings`; missing bench layers raise `ValueError` during training).
  - `n_colour_ids`: count of distinct `color_id` entries in that namespace on the graph.

### Command line

`paragvae` trains one arm on one graph, clusters the embedding, and writes JSON:

```bash
paragvae INPUT [--arm gcn] [--clustering kmeans] [--n-clusters K] [--seed 0] [-o result.json]
```

- `INPUT` (or `-i/--input INPUT`) is a built MetaMetro bench directory (`manifest.yaml` with `status: built`) or a CGT directory (`metadata.yaml`, `indptr.npy`, `indices.npy`; the CGT's `metadata.yaml` also works). A contract-only bench, a missing path, or any other directory is an error (exit 1). No input is an argument error (exit 2).
- `--arm` is `gcn` (default), `sage`, `gat`, or `transformer`, trained with the standard loss on the CGT features and topology.
- `--clustering` is `kmeans` (default), `hdbscan`, or `vamb`. `kmeans` uses `--n-clusters`, or the number of gold taxa of a bench; a CGT or a bench without `ground_truth/taxon_nodes.tsv` needs `--n-clusters` for `kmeans`. `--n-clusters` with `hdbscan` or `vamb` is an error. A `k` above the node count is clamped to the node count.
- `--seed` (default 0) seeds training and `kmeans` clustering. `vamb` always uses its own fixed seed 0 and `hdbscan` takes no seed, so `--seed` changes only their training.
- `--max-epochs` (60) and `--patience` (8) must be at least 1, and `--lr` (0.05) must be finite and greater than 0. The defaults match `configs/datasets.yaml`.
- `-o/--output` is a file path, or `-` (default) for stdout. It is checked before training: its directory must exist and it must not be an existing directory. A bad input or output exits 1 with `paragvae: error: ...`; a missing input or unknown flag exits 2.

The JSON has `status` (`ok`), `ok`, `input_path`, `input_kind` (`metametro_bench` or `cgt`), `paragvae_version`, `arm`, `n_layers`, `loss`, `clustering`, `seed`, `n_nodes`, `n_edges`, `n_features`, `embedding_dim`, `epochs`, `stopped_early`, `n_clusters`, `cluster_sizes`, `node_ids`, `clusters` (one cluster id per node, in `node_ids` order), and `metrics`. `metrics` is `null` without gold; on a bench with `ground_truth/taxon_nodes.tsv` it holds `f1`, `ari`, `n_labelled`, and `n_classes` from `paragvae.score.evaluate`, the registry score. The same run is `paragvae.baseline.run_pipeline(input_path, arm=..., clustering=..., n_clusters=..., seed=...)` in Python.

```bash
python -c "from metametro.bench import build; build('bubble_strain_3_n50', outdir='/tmp/b3')"
paragvae /tmp/b3 --arm gcn --seed 0 -o /tmp/b3.json
```

Bundle folders come from `VAEGBIN_DATA` or `vaegbin_data` in `configs/datasets.yaml`. Gold tables for AMBER come from the `gold:` map in that file or from `VAEGBIN_GOLD_<NAME>` (for example `VAEGBIN_GOLD_STRONG100`). A gold file is a CAMI TSV or a CSV with `contig_id`, `genome_id`, and `length`.

The grid flag `amber` (default `auto`) controls that stage:

- `auto`: if those gold paths are empty, AMBER is skipped with one warning; contig F1 and ARI are still computed, and the `amber_*` columns in `results.csv` stay empty
- `true`: require gold and stop with an error if it is missing
- `false`: skip AMBER even when gold is present

## Tests

```bash
pytest -m mandatory    # every commit
pytest                 # mandatory and optional
```

## License

MIT. See [LICENSE](LICENSE). Development rules are in [CONTRIBUTING.md](CONTRIBUTING.md).
