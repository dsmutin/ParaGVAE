# Toy example

Builds the in-process MetaMetro bench `bubble_strain_3_n50` (205 unitigs, 3 taxa) in a temporary directory, runs `paragvae` on it with the default `gcn` arm and k-means, and checks the result.

## Setup

```bash
conda env create -f ../../environment.yml
conda activate paragvae
cd examples/toy
```

## Run

```bash
python run.py
```

Expected: exit code 0 and a JSON summary with `"status": "ok"`, `"ok": true`, 205 nodes, 3 clusters, and `metrics` (F1 and ARI against the bench gold). Nothing is written into the repository.
