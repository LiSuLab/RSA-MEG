# Methods computed by RSA-MEEG 0.3

This page defines what the 0.3 interface computes. The computations are those of the analysis functions of the accompanying paper (`python/rsa_meeg/v3core/`, byte-identical to the files that were run); the interface adds argument checks and the defaults. Notation: `Y[v, r, c]` is the single-trial estimate at source (or channel) `v`, repetition `r` and condition `c`, with `R` repetitions and `C` conditions; condition means `Ym[v, c]` are averages over repetitions; residuals `E[v, r, c] = Y[v, r, c] - Ym[v, c]`; `N = R C`.

## Model-free source maps

**Cross-validated ANOVA map (U1).** For each source, the between-condition variance estimated across independent repetitions divided by the pooled within-condition variance. With `m[r, c]` the response of repetition `r` centred across conditions,

```text
U1 = [ 1/(R(R-1)) * sum_{r != r'} sum_c m[r, c] m[r', c] / (C - 1) ]  /  [ sum_{r,c} E[r, c]^2 / (C (R - 1)) ]
```

The numerator pairs only different repetitions, so noise alone gives a map centred on zero. For an even number of repetitions its value equals the average over all balanced half-splits of the repetitions. `anova_maps` also returns the classic one-way F ratio, `F = R sum_c (Ym[c] - mean_c Ym)^2 / (C - 1)` divided by the same within-condition variance.

**Neighbourhood ANOVA map (U3).** U1 averaged over the sources of each searchlight neighbourhood. It is the companion map of every source-space searchlight.

**Encoding model (U2).** Per source, the correlation between the condition means and their predictions from a regression on the model features, each condition predicted from folds that leave it out (`v3core.simlib.methods.u2`).

## Source-space searchlight RSA

A searchlight neighbourhood holds the sources within the radius of its centre (geodesic distance in the paper). Each searchlight RDM is compared with the model RDM by Spearman correlation: the data distances are ranked in a stable order and the model distances with ties averaged; the map value is the correlation of the two rank vectors.

**Correlation RSA (M1).** The pattern of a condition is its mean over repetitions at the sources of the neighbourhood. Each pattern is centred across those sources and scaled to unit length; the distance between two conditions is one minus the Pearson correlation of their patterns.

**Crossnobis with diagonal normalisation (M2d).** For each source and condition pair, the cross-validated squared difference

```text
d_v(i, j) = 1/(R(R-1)) * sum_{r != r'} (Y[v, r, i] - Y[v, r, j]) (Y[v, r', i] - Y[v, r', j])
```

is scaled by the source's residual variance `s_v^2 = sum_{r,c} E[v, r, c]^2 / N`, and the searchlight distance is the sum over the neighbourhood, `D(i, j) = sum_{v in neighbourhood} d_v(i, j) / s_v^2`. Because the products pair different repetitions, the expected distance is zero when two conditions have the same expected pattern.

**Crossnobis without normalisation (M2e)**, available as `method="M2e"`, sums the same distances without the scaling, `D(i, j) = sum_{v in neighbourhood} d_v(i, j)`.

**Crossnobis with full normalisation (M2)** whitens the patterns of each neighbourhood with its Ledoit-Wolf shrunk residual covariance before the cross-validated distance (`v3core.simlib.methods.searchlight_rsa`). The 0.3 source-space interface uses diagonal normalisation; full normalisation is the sensor and ROI setting below.

## Sensor and ROI RSA

**Crossnobis with full normalisation.** Each retained epoch minus its condition mean gives residual vectors (one per epoch and sample; conditions with at least two retained epochs). Their Ledoit-Wolf shrunk covariance `S` gives the whitening matrix `S^(-1/2)` (symmetric inverse square root, eigenvalues floored at 1e-12 of the largest), applied to every sample. The pattern of an epoch in a window concatenates the whitened channels over the window's samples. For conditions `i`, `j` and repetitions `a != b`,

```text
D(i, j) = sum_{a != b} q_ab(i, j) (x[i, a] - x[j, a]) . (x[i, b] - x[j, b])  /  ( sum_{a != b} q_ab(i, j) * n_features )
```

where `q_ab(i, j) = 1` when both conditions are present in both repetitions `a` and `b`, and `n_features` is channels x samples of the window. Every condition pair needs at least one such repetition pair.

**Correlation distance**, reported alongside: one minus the Pearson correlation between condition-mean patterns (channels x samples of the window, in sensor units).

**Model comparison.** `compare_models` gives the partial Spearman correlation between each data RDM and each model RDM: the data RDM, the models and the covariate RDMs are ranked (ties averaged), an intercept and the covariate ranks are regressed out of the data ranks and the model ranks, and the residuals are correlated. With `rank=False` the same is done on the raw values (partial Pearson).

## Group inference

**Sign-flip test** (`signflip_test`). One-sided test of the group mean of one value per participant. Every sign pattern is enumerated for up to `max_exhaustive` participants (default 16; 10,000 random patterns, seed 0, above that); `p` is the fraction of patterns whose mean is at least the observed mean, the observed pattern included.

**Cluster-mass tests.** `cluster_test_windows` (time windows) and `cluster_test_graph` (sources on a mesh, or sources x windows) are two-sided: clusters are formed at `|t| > t(1 - p_thresh/2, N - 1)` separately for positive and negative values, a cluster's mass is the sum of its `t` values, and the family-wise `p` of a cluster is the fraction of sign patterns whose largest absolute cluster mass reaches it. `signflip_cluster_test` is the one-sided mesh version of the simulation benchmark (clusters at `t > t(1 - alpha, N - 1)`, every sign pattern).

**Max-statistic threshold** (`maxstat_threshold`). The threshold of a group map is the 95th percentile of the maxima of the same map computed on null groups; the map is significant where it exceeds the threshold.

## Benchmark scoring

**Cluster outcome** (`score_clusters`). The clusters of a significance map are the connected components of its significant sources on the mesh. A cluster is true when the peak of the group map within it lies in the truth region and false otherwise; a map is scored `only_true`, `true_plus_false`, `only_false` or `none`.

**Peak localisation error** (`peak_error`). The geodesic and Euclidean distance from the peak of the group map to the nearest source of the simulated patch, zero when the peak lies in the patch.

## MEG+EEG helpers (experimental)

**Joint readout.** MEG and EEG data, each whitened with its own residual covariance, stacked along the channel axis.

**Distance-sum fusion.** The crossnobis distances of each modality, each computed on its own whitened data without division by the feature count, summed and divided once by the joint feature count. With the same retained epochs in both modalities this equals crossnobis on the stacked block-whitened data, a noise model with separate MEG and EEG blocks.
