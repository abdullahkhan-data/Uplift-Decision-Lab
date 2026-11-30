# Model card: Hillstrom e-mail uplift models

Format follows Mitchell et al., *Model Cards for Model Reporting* (2019). Numbers come from
the committed runs in [`results/`](../results); regenerate them with `make reproduce`.

## Model details

- **What:** conditional average treatment effect (uplift) models that estimate, for each
  customer, the change in two-week spend (and, in a second run, in purchase probability)
  caused by a men's merchandise e-mail and by a women's merchandise e-mail, each versus no
  e-mail.
- **Estimators compared:** S-, T- and X-learners, transformed-outcome learner and
  DR-learner, all on histogram gradient-boosted trees (scikit-learn). The primary model is
  chosen automatically by mean Qini coefficient on a validation split of the training data.
- **Version:** uplift-decision-lab 0.1.0. Seeds, library versions and the git commit of
  each run are recorded in `results/<run>/results.json` under `metadata`.
- **Licence:** code Apache-2.0. The data is not redistributed (see below).

## Intended use

- Demonstrating and teaching an end-to-end uplift workflow: estimation, held-out
  evaluation, budget-constrained targeting, policy valuation and measurement design.
- A template for retail and e-commerce teams to run on their *own* randomised campaign
  data, after re-validating every step on that data.

**Out of scope:** decisions about credit, insurance, employment, housing or any other
eligibility decision; targeting on protected characteristics; use without a randomised
control group; use of these fitted models on any other customer base.

## Data

- **Source:** Kevin Hillstrom, *MineThatData E-Mail Analytics and Data Mining Challenge*
  (2008). 64,000 customers who purchased in the previous twelve months, randomised in
  equal thirds to a men's e-mail, a women's e-mail or no e-mail; outcomes recorded over
  the following two weeks.
- **Features:** months since last purchase, past-year spend, whether the customer bought
  men's or women's merchandise, new-customer flag, area type (urban, suburban, rural) and
  purchase channel. No personal identifiers.
- **Split:** 50% train (of which 25% is used for estimator selection) and 50% held out for
  evaluation and decisions, stratified by arm, seed 42.
- **Licence status:** published without an explicit licence. The loader downloads the file
  from the original source, verifies SHA-256
  `0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece` and caches it locally;
  only aggregate results are committed.

## Metrics

Qini coefficient and AUUC (normalised against the ex-post oracle), uplift@30%, calibration
slope across deciles, all with 95% stratified bootstrap intervals; policy value with
doubly robust scores and 95% normal intervals. Definitions: [methodology](methodology.md).

## Results

See the README results table and `results/*/memo.md`. In short:

- On **spend**, the effect of each e-mail varies little across customers that the
  available features can detect. No estimator ranks customers for the men's e-mail better
  than random (every Qini interval includes zero or lies below it); for the women's e-mail
  only the transformed-outcome learner's interval is above zero. The uplift-targeted plan
  is not reliably more profitable than random selection at the same budget. The large, reliable gain comes from *which* e-mail is sent:
  the men's e-mail produces more incremental spend than the women's e-mail.
- The **synthetic** run, where true effects are known, shows the same pipeline separating
  responders from non-responders clearly, so the weak Hillstrom ranking is a property of
  the data rather than of the method.

## Ethical considerations and fairness

- The fairness screen compares targeting rates across area types. A ratio below the
  four-fifths rule of thumb is flagged in the memo for review; for marketing e-mail this
  is a screening signal, not a legal test, and the right response depends on context
  (for example, whether a group is being excluded from a valuable offer).
- Exclusion rules (here, a one-month contact cool-down after a purchase) are applied before
  optimisation and reported with counts.
- Customers predicted to react negatively ("sleeping dogs") are never contacted.

## Caveats and limitations

- **Small, noisy effects.** Spend is zero for about 99% of customers in two weeks; per-
  customer effects are cents to a few dollars, so individual-level rankings are uncertain.
- **One campaign, one period (2008).** Effects may not transfer to other seasons, creative,
  channels or customer bases.
- **Economics are assumptions.** Contact cost ($0.10) and margin (35%) are illustrative;
  results scale with them, which the sensitivity analysis and the site's simulator show.
- **Model-based versus measured value.** The optimiser maximises predicted value; the memo
  reports doubly robust measured value. Where they differ, trust the measured value.
- **Holdout power.** With effects this small, a single campaign wave with a capped holdout
  is under-powered; pool several waves before drawing conclusions.
