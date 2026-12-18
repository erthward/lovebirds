# lovebirds: core model equations

Transcribed by Claude from `src/lovebirds/main.py` (2026-12-18), for the Methods and Fig 1. Notation
uses the planned renames (niche width s -> sigma, niche centre -> mu). Symbols marked [NOTATION?] are
Claude's proposals, to settle before the draft (see the bottom of this file).

Indices: species $i = 1, \dots, \gamma$; environmental layer $k = 1, \dots, K$; study-area cell $x$;
survey $j$.

## 1. Parameterization (user inputs)

- Landscape: $e_k(x)$, $K$ environmental raster layers.
- Turnover: $f_k(e)$, $K$ turnover functions, each a non-negative combination of $n$ I-spline basis
  functions $I_m$ (order 3, on user-given knots), so monotone non-decreasing:
  $$f_k(e) = \frac{1}{n} \sum_{m=1}^{n} \beta_{km} I_m(e), \quad \beta_{km} \ge 0$$
  (given as knots and coefficients, or converted from a fitted GDM curve).
- Species pool: $\gamma$ (number of species); $\tilde{\sigma}_k$ (median niche width on layer $k$) and
  $\tau$ (log-SD of niche widths) [NOTATION?]; $\sigma_{\min}$ (floor on niche widths); $w(x)$ (niche-centre
  weights); $P_{\min}$ (presence probability guaranteed at each species' anchor) [NOTATION?];
  $\lambda_{\max}$ (maximum expected abundance); optionally $d_i$ (detection probabilities).
- Observation: survey count $n_s$ and sampling weights $v(x)$; effort $\epsilon_j$ [NOTATION?]; output
  data type.

## 2. Community simulation

The landscape in turnover units (every niche quantity lives on these axes):
$$u_k(x) = f_k(e_k(x))$$

### 2a. Species (each species $i$)

Niche widths, independently per species and layer (lognormal, truncated below by redrawing, not
clipping):
$$\sigma_{ik} \sim \mathrm{LogNormal}(\ln \tilde{\sigma}_k, \tau^2), \quad \sigma_{ik} \ge \sigma_{\min}$$

Anchor cell, drawn in proportion to the niche-centre weights (uniform if none given):
$$a_i \sim \mathrm{Categorical}\big(w(x) / \textstyle\sum_{x'} w(x')\big)$$

Niche centre: the anchor's environment, nudged by a standard normal displacement measured in the
species' own niche widths, truncated so that the anchor keeps $P \ge P_{\min}$:
$$z_i \sim \mathcal{N}(0, I_K) \;\Big|\; \textstyle\sum_k z_{ik}^2 \le -2 \ln P_{\min}$$
$$\mu_{ik} = u_k(a_i) + \sigma_{ik} z_{ik}$$

Maximum expected abundance (default; user-settable per species):
$$\lambda_i \sim \mathcal{U}(1, \lambda_{\max})$$

Detection probability: $d_i = 1$ by default; optionally $d_i \sim \mathcal{U}(0, 1)$ or user-given.

### 2b. Communities (each cell $x$, each species $i$)

Squared distance from the niche centre, in niche-width units:
$$D_{ix}^2 = \sum_{k=1}^{K} \left( \frac{u_k(x) - \mu_{ik}}{\sigma_{ik}} \right)^2$$

Presence probability (a Gaussian hill with peak 1; axes independent):
$$P_{ix} = \exp\!\left(-D_{ix}^2 / 2\right)$$
(optional: $P_{ix} \ge t \Rightarrow P_{ix} = 1$, `prob_pres_thresh_round_to_1`)

Presence and abundance:
$$Z_{ix} \sim \mathrm{Bernoulli}(P_{ix})$$
$$N_{ix} = Z_{ix} \cdot \max\big(1, \mathrm{Poisson}(P_{ix} \lambda_i)\big)$$

Emergent (not set): richness $\alpha(x) = \sum_i Z_{ix}$, with $E[\alpha(x)] = \sum_i P_{ix}$; range
sizes; the species-area relationship; turnover along each layer.

### 2c. Environmental change (optional)

$e_k \to e'_k$: niches ($\mu_{ik}$, $\sigma_{ik}$, $\lambda_i$) stay fixed; $u$, $P$, $Z$, and $N$ are
recomputed (values must stay within the turnover functions' ranges).

## 3. Observation simulation

Survey sites: cell drawn in proportion to $v(x)$, location uniform within the cell (or one survey per
cell).

For survey $j$ in cell $x_j$:
- census: $C_{ij} = N_{ix_j}$
- structured survey, effort $\epsilon_j \in [0, 1]$ (binomial thinning):
  $$C_{ij} \sim \mathrm{Binomial}(N_{ix_j}, \epsilon_j d_i)$$
- presence-only (no effort): one record per survey, species $i$ drawn with probability
  $$\frac{N_{ix_j} d_i}{\sum_{i'} N_{i'x_j} d_{i'}}$$

Output data type: counts $C_{ij}$ or presences $\mathbb{1}[C_{ij} > 0]$, with or without zeros for
species not observed (zeros mix true absences with missed species).

($d_i$ enters only if `by_detect_prob`; otherwise $d_i = 1$ here.)

## 4. Analysis (built in: GDM)

Fitted turnover functions $\hat{f}_k$ compared with the inputs $f_k$, as shares of summed height over
each layer's occupied range; PCA of $\hat{f}_k(e_k(x))$ -> RGB map.

## notation to settle [NOTATION?]

1. Effort was $f$ in the old diagram, which clashes with the turnover functions $f_k$; proposed
   $\epsilon$.
2. `min_niche_overlap` was $p$, too close to $P$; proposed $P_{\min}$.
3. `niche_s_median` and `niche_s_logsd`: proposed $\tilde{\sigma}_k$ (median) and $\tau$ (log-SD);
   $\sigma_\sigma$ would read as "SD of sigma", but it's a log-SD.
4. Survey sampling weights $v(x)$ vs niche-centre weights $w(x)$: two different weight rasters; keep
   both letters distinct.
