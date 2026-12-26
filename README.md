# One Representation or Thirty? Rank Evaluation under Changes of Representation

When a predictor gives several scores for the same object, ranking the means need not describe what happens when each object is shown once. The scripts below compare those evaluations on fixed predictions for 500 Boolean functions and 500 molecules. They also bound how much the expected rank correlation can change if the choices across rows are dependent.

The inputs are the stored predictions and targets. No training, GPU, chemical software or model weights are needed.

[Paper and version history](https://doi.org/10.5281/zenodo.19097225) · [Reproduction instructions](REPRODUCE.md)

## Reproduce the tables

Tested with Python 3.11.2, NumPy 1.24.2 and SciPy 1.10.1 on Linux. Use an empty working directory. Replace `/repo` by the checkout path and keep the data layout unchanged.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B /repo/src/rank_audit.py
python3 -B /repo/src/rank_variance.py
python3 -B /repo/src/coupling_bounds.py
python3 -B /repo/src/exact_rank_bounds.py > exact_rank_bounds.json
```

Leave assertions enabled. The reader checks the SHA-256 of each matrix. The first report `rank_results.json` is stored as [rank_audit.json](data/rank_audit.json). The other reports keep their names in [data](data). Last-bit differences in floating-point reports can depend on platform and library versions.

- [Variance and paired comparisons](data/rank_variance.json) reports the 8,192 object resamples of the fixed-denominator statistic. The separate intervals from the first script use ordinary Spearman normalization.
- [Pairwise assignments](data/coupling_bounds.json) use SciPy. [Integer checks](data/exact_rank_bounds.json) use a separate sorted matching rule with exact outward rounding. Intervals and minimum gaps in that file are in millionths.
- The Boolean panel is [fig1_predictions.npz](data/fig1_predictions.npz). The seven molecular prediction files in [qm9-smiles/data](qm9-smiles/data) contain row indices, targets and model scores, not molecular structures. Column zero is designated. Each other position counts even if its value is repeated. The rows are matched by index and label, not by string identity.
- The paper uses the six panels NPN, all, control_duplicate, control_noise, control_smiles_aug and 7x_augment. The two extra molecular files are included for comparison and identity checks. They do not increase the number of independent samples.

Molecular targets derive from Ramakrishnan, Dral, Rupp and von Lilienfeld, [QM9](https://doi.org/10.1038/sdata.2014.22), [data record](https://doi.org/10.6084/m9.figshare.978904_D12), CC0. The repository license covers the project code. The underlying data retain their original terms.

## Check the mathematical steps

With elan installed, run the following in `src` using the pinned toolchain and package manifest.

```sh
lake exe cache get Mathlib.Tactic
lake env lean --trust=0 RankChecks.lean
```

The [eight local lemmas](src/RankChecks.lean) cover pair exchanges and the algebra of ties. The variance decomposition and joint-distribution argument are proved in the article. No claim of full formalization is made.

## Version note

The article evaluates a fixed distribution of recorded presentations. It supersedes claims of inevitable leakage and of a uniquely identified training mechanism. [Earlier code and documentation](https://github.com/crabsatellite/canonicalization-leakage/tree/9f2b51225ed78ec3d06b037a44496a3360d25a2e) remain available.
