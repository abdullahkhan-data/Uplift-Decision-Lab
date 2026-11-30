# Methodology

This page states exactly what the code computes. Notation: customer features $x$, arm
$T \in \{0, 1, \dots, K\}$ with $0$ = control, outcome $Y$ (for example two-week spend),
potential outcomes $Y(k)$, propensities $e_k(x) = P(T = k \mid x)$ and arm means
$\mu_k(x) = E[Y \mid x, T = k]$.

The target of every estimator is the conditional average treatment effect (CATE, "uplift")
of each treatment against control:

$$\tau_k(x) = E[Y(k) - Y(0) \mid X = x], \qquad k = 1, \dots, K.$$

Under randomisation (or unconfoundedness and overlap) $\tau_k(x) = \mu_k(x) - \mu_0(x)$.
Every estimator returns an $n \times K$ matrix of $\hat\tau_k(x)$.

## 1. Estimators

| Estimator | Idea | Notes |
|---|---|---|
| S-learner | One model $\hat\mu(x, t)$ with the arm as a one-hot feature; $\hat\tau_k = \hat\mu(x, k) - \hat\mu(x, 0)$ | Data-efficient; regularisation can shrink effects towards zero. |
| T-learner | One model per arm; $\hat\tau_k = \hat\mu_k - \hat\mu_0$ | Simple; differences of two noisy fits are noisy. |
| X-learner (Künzel et al., 2019) | Impute $D^1 = Y - \hat\mu_0(x)$ for arm-$k$ customers and $D^0 = \hat\mu_k(x) - Y$ for controls, regress each on $x$, combine $\hat\tau_k = g(x)\hat\tau^0 + (1 - g(x))\hat\tau^1$ with $g = e_k/(e_k + e_0)$ | Strong with unbalanced arms. Imputations always use a model not fitted on that customer. |
| Transformed outcome (Athey & Imbens, 2015) | For arms $\{0, k\}$ with $W = 1[T = k]$ and $e = P(W = 1 \mid x)$: $Y^* = Y (W - e) / (e(1 - e))$ has $E[Y^* \mid x] = \tau_k(x)$; regress $Y^*$ on $x$ | Unbiased but high variance. With binary $Y$ and $e = 1/2$ it equals the class-transformation method (Jaskowski & Jaroszewicz, 2012). |
| DR-learner (Kennedy, 2023) | Regress the AIPW pseudo-outcome $\phi_k = \Gamma_k - \Gamma_0$ (below) on $x$, with cross-fitted nuisances | Doubly robust; error depends on the product of nuisance errors. |

**Propensities.** `empirical` (arm shares; right for an RCT), *known* (pass the design
probabilities, as for Hillstrom: 1/3 per arm) or *model-based* (any classifier), clipped to
$[c, 1 - c]$ (default $c = 0.01$) and renormalised.

**Cross-fitting.** Nuisance models are fitted on $F - 1$ folds (stratified by arm, default
$F = 5$) and predicted on the held-out fold, so no customer's pseudo-outcome uses a model
trained on that customer (Chernozhukov et al., 2018).

## 2. Doubly robust scores

$$\Gamma_a(x_i) = \hat\mu_a(x_i) + \frac{1[T_i = a]}{\hat e_a(x_i)}\big(Y_i - \hat\mu_a(x_i)\big).$$

$E[\Gamma_a \mid x] = \mu_a(x)$ if either $\hat\mu_a$ or $\hat e_a$ is correct. These scores
drive the DR-learner, policy evaluation and the per-decile tables on the site.

## 3. Evaluation metrics (held-out data only)

For treatment $k$, restrict to arms $\{0, k\}$, rank customers by $\hat\tau_k$ (descending)
and let $n_t(n), n_c(n), R_t(n), R_c(n)$ be treated/control counts and outcome sums among
the top $n$. Tied scores are kept together: curves are evaluated only at the end of each
tie group.

- **Uplift curve** (Rzepakowski & Jaroszewicz, 2012):
  $U(n) = \big(R_t/n_t - R_c/n_c\big) \cdot n$ - incremental outcome if the top $n$ were
  treated. $U(N) / N$ is the difference in means.
- **Qini curve** (Radcliffe, 2007): $Q(n) = R_t - R_c \, n_t / n_c$.
- **Areas** use $x = n/N \in [0, 1]$ and $y$ divided by $N$ (outcome per customer). The
  random-targeting reference is the straight line to the curve's end point.
- **Qini coefficient** $= \dfrac{A(Q_{\text{model}}) - A(Q_{\text{random}})}{A(Q_{\text{oracle}}) - A(Q_{\text{random}})}$,
  where the oracle ranks by the ex-post score $Y W - Y(1 - W)$ (treated buyers first,
  control buyers last). 1 = oracle ranking, 0 = random, < 0 = worse than random.
- **AUUC** is the same normalisation applied to the uplift curve.
- **Uplift@k**: treated mean minus control mean among the top $\lceil kN \rceil$ customers.
- **Bootstrap intervals**: percentile intervals from 200 stratified resamples (each arm
  resampled within itself, so arm sizes are fixed as in the design).
- **Calibration by decile**: equal-size bins of $\hat\tau_k$; observed uplift per bin is the
  difference in means with Welch standard error $\sqrt{s_t^2/n_t + s_c^2/n_c}$. The
  *calibration slope* is the inverse-variance weighted slope of observed on predicted bin
  means (1 = predicted differences are realised one-for-one).

## 4. Policy value

A policy $\pi(x) \in \{0, \dots, K\}$ has value $V(\pi) = E[Y(\pi(X))]$. Estimators:

- IPW: $\hat V = \frac1n \sum_i 1[T_i = \pi(x_i)] Y_i / e_{\pi(x_i)}(x_i)$;
- DR: $\hat V = \frac1n \sum_i \Gamma_{\pi(x_i)}(x_i)$ (Dudík et al., 2011; Athey & Wager, 2021).

The incremental value over contacting nobody uses paired scores
$g_i = \Gamma_{\pi(x_i)}(x_i) - \Gamma_0(x_i)$, with standard error $\mathrm{sd}(g)/\sqrt n$; totals
are $n \bar g$ with a normal 95% interval. Incremental profit uses
$v_{\pi(x_i)} g_i - c_{\pi(x_i)}$ per customer. Tests verify that DR and IPW intervals cover
the true value on synthetic data and that IPW intervals have close to nominal coverage in
a 300-replication simulation.

## 5. Decision layer

**Economics.** Treatment $k$ costs $c_k$ per contact; one unit of outcome is worth $v_k$
(gross margin for revenue, profit per conversion for a binary outcome). Net value
$v_{ik} = v_k \hat\tau_k(x_i) - c_k$.

**Optimisation** (multiple-choice knapsack):

$$\max_x \sum_{i,k} v_{ik} x_{ik} \;\text{ s.t. }\; \sum_k x_{ik} \le 1,\; \sum_{i,k} c_k x_{ik} \le B,\; \sum_{i,k} x_{ik} \le C,\; \sum_i x_{ik} \le C_k,\; x_{ik} \in \{0,1\}.$$

The greedy solver takes increments of each customer's upper convex hull of
(cost, value) options in order of value per unit cost (Sinha & Zoltners, 1979) and reports
the LP-relaxation optimum as an upper bound; the exact solver is a HiGHS MILP. Only
positive-value actions are ever selected, and excluded customers are never contacted.

**Sensitivity.** Budget frontier (re-optimised at 0.25x to 2x the budget), a cost x margin
grid (re-optimised) and a tornado in which the plan is fixed and one assumption moves by
+/-20% (cost, value per unit, uplift size).

**Guardrails.** Exclusion rules before optimisation; a random holdout of the selected
customers, drawn within each treatment; a targeting-rate ratio across groups compared with
the four-fifths screening threshold; minimum segment sizes for any rule shown to users.

**Experiment design.** Two-sided normal-approximation formulas (Fleiss et al., 2003). For
proportions with allocation ratio $r = n_t / n_c$:

$$n_c = \frac{\big[z_{1-\alpha/2}\sqrt{\bar p \bar q (1 + 1/r)} + z_{1-\beta}\sqrt{p_c q_c + p_t q_t / r}\big]^2}{(p_t - p_c)^2}, \qquad \bar p = \frac{p_c + r p_t}{1 + r}.$$

For means: $n_c = (z_{1-\alpha/2} + z_{1-\beta})^2 \sigma^2 (1 + 1/r) / \delta^2$. The holdout
size is the smallest fraction (from 5%, in 0.5-point steps) reaching the target power at
the expected per-customer effect. The test suite checks the proportions formula against
R's `power.prop.test` (3,841 per group for 10% vs 12%).

## 6. Segments

A depth-3 regression tree (minimum leaf size = minimum segment size) is fitted to the
selected model's training-set predictions, so each leaf is a readable rule. Each leaf's
effect is then re-measured on held-out data as a difference in means with a 95% interval
and labelled *Persuadables* (interval above 0), *Sleeping dogs* (below 0) or *Uncertain*.

## 7. Estimator selection

With `primary_estimator: auto`, the training half is split again (75/25); each estimator
is fitted on the 75% and scored by mean Qini coefficient across treatments on the 25%. The
winner is then refitted, with all others, on the full training half. Test data is never
used for selection.

## References

- Athey, S., & Imbens, G. (2015). Machine learning methods for estimating heterogeneous causal effects. *arXiv:1504.01132*; and Athey & Imbens (2016), Recursive partitioning for heterogeneous causal effects, *PNAS* 113(27).
- Athey, S., & Wager, S. (2021). Policy learning with observational data. *Econometrica* 89(1).
- Chernozhukov, V., et al. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal* 21(1).
- Dudík, M., Langford, J., & Li, L. (2011). Doubly robust policy evaluation and learning. *ICML*.
- Fleiss, J. L., Levin, B., & Paik, M. C. (2003). *Statistical Methods for Rates and Proportions*, 3rd ed. Wiley.
- Hillstrom, K. (2008). The MineThatData E-Mail Analytics and Data Mining Challenge.
- Jaskowski, M., & Jaroszewicz, S. (2012). Uplift modeling for clinical trial data. *ICML Workshop on Clinical Data Analysis*.
- Kennedy, E. H. (2023). Towards optimal doubly robust estimation of heterogeneous causal effects. *Electronic Journal of Statistics* 17(2).
- Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS* 116(10).
- Radcliffe, N. J. (2007). Using control groups to target on predicted lift: building and assessing uplift models. *Direct Marketing Analytics Journal* 1(3).
- Rzepakowski, P., & Jaroszewicz, S. (2012). Decision trees for uplift modeling with single and multiple treatments. *Knowledge and Information Systems* 32(2).
- Sinha, P., & Zoltners, A. A. (1979). The multiple-choice knapsack problem. *Operations Research* 27(3).
