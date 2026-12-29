# From frozen features to an edited ranker

[Paper, v1](https://arxiv.org/html/2612.40698v1) · [Input contract](data.md) · [Run the example](../README.md)

## Score and fit

A document feature $h_i$ is the final normalized representation of the last valid token for one query-document input. The readout $w_0$ and five ordered cutpoints define the base score in Eq. 1.

$$
z_i = w_0^\top h_i,\qquad s_i = 5 - \sum_{k=1}^{5}\sigma(c_k-z_i).
$$

[Head](../src/scalpel/head.py) uses latent gaps during fitting and satisfaction scores during evaluation. The sigmoid transform is monotone, yet FP32 scores can tie at saturation. Cutpoints stay fixed throughout editing. For the synthetic warm start, AdamW minimizes five binary cross-entropies against targets $\mathrm{clip}(5y/3-k,0,1)$ for $k=0,\ldots,4$. Positive softplus increments keep cutpoints ordered.

For each exact query, construct all ordered pairs with $y_H>y_L$. Let $a=\min(2,y_H-y_L)$. The requested change is

$$
b_{HL} = \max(0, a -(h_H-h_L)^\top w_0).
$$

A satisfied pair contributes a zero target **and a row in the design matrix**. For example, a pair with current gap 3 and desired margin 2 still penalizes moving the gap. Dropping that row changes the curvature of the fit.

In [statistics](../src/scalpel/solver.py), $S$ is diagonal with per-coordinate target RMS values floored at $10^{-6}$. Set $F_{HL}=(h_H-h_L)^\top S^{-1}$ and $\theta=S\Delta w$. Normalize pair weights within each query to its specified weight, then normalize across eligible queries. By default any pair touching an incoming top-ten document gets a factor of 1.5 before normalization. This factor and the input weight field are configurable substitutes for the source mixture in Appendix E.

## What replay protects

With $N$ total reference records, define the row $P_i=(h_i-\bar h_{q(i)})^\top S^{-1}/\sqrt{N}$. Subtracting the query mean removes uniform offsets. For two reference documents, changes of $(2,2)$ cost zero, whereas $(2,-2)$ change their relative position by four score units. This uses unlabeled records. The four **labeled** replay panels are separate selection data.

The head path specializes Eqs. 2 and 4 to a zero replay target. Write $G=F^\top\Omega F$, where $\Omega$ contains the normalized pair weights.

$$
\mathcal L=\lVert\Omega^{1/2}(F\theta-b)\rVert^2_2+
 p\lVert P\theta\rVert^2_2+\lambda\lVert\theta\rVert^2_2
$$

$$
M=G+pP^\top P,\quad \lambda=r\,\mathrm{tr}(M)/d,\qquad
(M+\lambda I)\theta=F^\top\Omega b .
$$

The solver accumulates FP64 products query by query and uses Cholesky. Zero trace returns the zero update. The cost of the dense factorization grows cubically in width. The pair enumeration grows quadratically in the length of each query. Use truncated candidate lists for large archives and hold them fixed for every comparison.

## Selection and evaluation

[Selection](../src/scalpel/selection.py) implements the direct-edit grid in Appendices B and E. For each of three folds, fit the RMS, Gram matrices and right-hand side on the other two target folds plus disjoint reference data. Each replay-panel family is assigned to one validation fold. Reuse each of 20 solves at seven strengths.

$$
w_{\mathrm{export}}=\mathrm{BF16}(w_0+\alpha S^{-1}\theta)
$$

Each family has one fold across both target collections. Pairs stay within individual queries. Pool counts over validation folds **before** computing the positive-to-negative ratio from Eq. 3. With correct, incorrect and tied counts $C,I,T$ the ratio is $(C+T/2)/(I+T/2)$. In JSON, `"inf"` means zero negative credit and `null` means no eligible pairs. Selection requires eligible pairs on each panel.

1. Require strict improvement on the primary collection and no decline on the secondary collection.
2. Require at least 99.5% of base PNR on **each** replay panel. A zero retention threshold disables this check.
3. Choose maximum primary PNR among passing settings, using grid order for exact ties. Refit once on all target development queries. If none pass, export the original head.
4. Reload the model. [Evaluate](../src/scalpel/metrics.py) reports pair credit gained and lost, PNR, and mean per-query accuracy over eligible queries. The separate general test checks that PNR dropped by at most 0.03 absolute. The result never feeds back into selection.

Paired bootstrap draws resample complete families with replacement and recompute both pooled ratios on each draw. The report gives percentile endpoints, the number of finite draws and the requested count. Undefined or infinite differences are excluded. If many draws are excluded, interpret the conditional interval cautiously. Use `--draws 0` to skip or `--draws 10000` for a larger run.

## Five-tensor experiment

[FinalBlock](../src/scalpel/block.py) takes hidden states $[N,L,d]$, right-padded lengths $[N]$, and query sizes that sum to $N$. It computes the last valid attention output for each sequence. [The example](../examples/last_block.py) uses width 16, 32 feed-forward units, 48 target records, 32 references and 16 held-out records. The seven binary conditions stand in for domain membership and combinations with time sensitivity, authority and authority demand. Only fitting consumes those labels.

| Fit | Implementation | What changes |
|---|---|---|
| H | Scaled independent head solve with a nonnegative gap target | One head correction |
| U | Rank eight units by lowest mean squared contribution. Fit eight probes including a constant (Eq. 6). Use the normalized readout direction and RMS sensitivity (Eq. 7). | Eight gate rows, up rows and down columns plus a second head correction |
| V | Differentiate latent scores with respect to value activations at frozen weights. Estimate trace-balanced output directions (Eq. 5), compress pair incidence, solve the dual (Eq. 8). | One value matrix |

For U, the up-projection basis contains six target principal components, eight probes and a constant direction. One solve restores the removed units. A second adds the signed margin error. Take their midpoint. For V, the example uses four directions, clips residuals to ±1 and coefficients to ±0.05, then limits the coefficient Frobenius norm to 5. Both H and V use a 4:1 source ratio after within-source normalization. U uses equal source weights. The three (protection, ridge) multiplier pairs are (10, 0.1), (1, 1) and (1, 1).

Install the mean of the two head corrections, all replacement units and the value update together. Rounding can change rank and invalidate the local linear approximation. The example reloads the BF16 state into an FP32 forward pass. Set `value_scale=0` in `edit_block` to remove V. The demonstration uses all calibration records for estimating directions and a dense incidence matrix, suitable for small pools. The paper uses a larger backbone, pilot sampling, more directions and deployment-scale evaluation.
