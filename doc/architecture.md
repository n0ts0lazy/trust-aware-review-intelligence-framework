# TARIF 2.0 architecture and experiment plan

The primary question is whether an ordinal text model improves recognition of **2–3-star reviews**, especially for products with little feedback. The secondary question is whether independent behavioral evidence improves trust-adjusted estimates. V1 reported middle F1 of 0.4931 on a rebalanced Electronics test set. A target of 0.65 is a research goal. Compare candidates on identical held-out IDs before attributing a change to the architecture.

**Current scope.** The Windows cache builders, risk rules and synthetic checks are implemented. The 10M population, learned heads, trained checkpoints, independent labels and decision thresholds remain pending. The [machine-readable manifest](v2-manifest.json) carries the active settings. [Cache preparation](cache-views.md) describes the inputs and safeguards.

## Sequence and ownership

1. Read the shared Electronics partitions created by the Windows Spark pipeline. Verify product isolation and record source hashes.
2. Audit development coverage, imbalance, text lengths and duplicate patterns. Reserve holdouts before selecting models.
3. Use the nested 1M pilot to check the satisfaction interface. Scale the same design to 8M training rows plus 1M validation and 1M test.
4. After training approval, fit satisfaction Stage A, then Stage B from the selected Stage A weights. Export product-disjoint out-of-fold text probabilities for risk training.
5. Build the risk view on the same IDs using full prior histories. Check pilot and full coverage, labels and temporal cutoffs. Stop for review.
6. After approval, train the FT-Transformer in a single stage and restore its best validation checkpoint.
7. Run satisfaction evaluation, risk evaluation and consolidated KPI analysis in that order. Package models only after a clean reload and single-versus-batch parity checks.

## Satisfaction model

Use DeBERTa-v3-small as the control backbone. Compare 256-token body-only input with title and body pairs in up to three 384-token windows, overlapping by 64 tokens and preserving the end. Pool with learned attention. Keep ratings and verification out of the encoder. Report errors on long, mixed, sarcastic and negated reviews.

The ordinal head estimates four cumulative probabilities q(k) = P(stars > k) with a common scalar score and ordered thresholds. Positive softplus increments enforce ordering. Differences between adjacent probabilities recover five nonnegative probabilities summing to one. Collapse them to low (1), middle (2–3) and high (4–5) for continuity. Retain expected stars and entropy. Check two-star and three-star errors independently.

Start with ordinal binary cross-entropy. Stage A tests capped inverse-frequency sampling. Stage B draws uniformly from the selected training view. Its class mix reflects the exposure-aware selection. Compare class weighting, focal loss and 180-day recency separately to avoid multiplying imbalance corrections. Calibrate temperature on reserved validation products. Measure macro F1, middle precision and recall, ordinal MAE, quadratic weighted kappa, calibration and selective coverage.

With independent annotations, test auxiliary sentiment, mixed-polarity and aspect heads. Initial loss proportions are 55% ordinal, 20% sentiment, 15% mixed and 10% aspect. Mask unavailable labels and renormalize active losses. Test whether ambiguity should attenuate the mismatch penalty. Mixed opinions alone should never establish manipulation.

## Risk model and explicit bias

The rule engine owns the manual priorities. DeBERTa supplies calibrated text evidence. The FT-Transformer will learn interactions between categorical embeddings and continuous feature tokens, with a pooled classification token and sigmoid output. Use frozen training medians, scales, missingness flags and category vocabularies. Keep rule points out of learned inputs. When evaluating against proxy labels, exclude the features used to construct those labels from the student experiment.

| Family and cap | Signal | Points | Evidence |
|---|---|---:|---|
| Trust, 3 | Unverified purchase | 2 | Purchase metadata |
| Trust | No helpful votes after 30 days | 1 | Dated vote observations |
| Reviewer, 4 | At least 10 previous reviews in 30 days | 2 | User history |
| Reviewer | At least 3 previous reviews in one hour | 2 | User history |
| Reviewer | At least 90% at one extreme | 2 | 90-day history, minimum 10 |
| Reviewer | Shift of at least 2 stars | 2 | Same history |
| Product, 3 | At least 5 previous reviews in 24 hours | 2 | Product history |
| Product | Burst at least 4 times the prior daily baseline | 1 | Previous 29 days, rate floor 1 |
| Product | Gap of at least 2 stars from prior mean | 1 | At least 20 reviews in 30 days |
| Content, 3 | One or five stars | 1 | Rating metadata |
| Content | Expected-star gap of at least 2 | 2 | DeBERTa, confidence at least 0.8 |
| Content | Short generic phrase | 1 | English lexical check |
| Content | Opposite title and body polarity | 1 | Two calibrated DeBERTa views |
| Coordination, 6 | Same author reuses text on another product | 3 | Exact normalized text |
| Coordination | Different authors copy text on one product | 3 | Exact normalized text |
| Coordination | Near duplicate within seven days | 3 | Shared prefix or suffix, token Jaccard at least 0.90 |
| Coordination | At least two peers share a prior product | 3 | Product and reviewer links |
| Coordination | Same peer across two prior products | 3 | Repeated synchronized activity |

Sum positive contributions within each family, apply its cap and divide by 19. No verified-purchase discount applies. Treat unavailable evidence as unknown and report coverage. Copy checks require 100 characters. Network checks use 24-hour proximity and a 90-day lookback. Recency has a separate 365-day half-life. The [earlier Q4 diagnostic](v2-risk-distribution.json) lacked dated vote and contextual predictions. Its scores do not measure fraud probabilities. Keep the cutoff open until independent validation.

## Evaluation and aggregation

Compare the rule, a simple baseline, behavior-only FT and contextual FT on matched reference IDs. Obtain independent outcomes or blinded dual annotation with adjudication and an uncertain class. Label suspicion separately from confirmed manipulation. Check labeling-function dependence and abstention. Use one imbalance correction per experiment. Report average precision, precision at a fixed review budget, recall, false-positive rate, Brier score, reliability and ROC-AUC.

For held-out reviews use expected stars from the satisfaction model and weights equal to one minus predicted risk. Compute the weighted mean over eligible rows and compare against unweighted predictions on those same IDs. Report observed ratings separately. The satisfaction index equals 25 times the adjusted mean minus 25. Normalize bucket shares with retained weight. Report removed mass, missing coverage, effective sample size and product counts. A zero denominator yields an unavailable estimate.

Use seeds 42, 43 and 44 and paired product-bootstrap 95% intervals. Compare the three-class control with ordinal, windowing, balancing and recency changes one at a time. Audit cold starts, unpopular products, languages, dissenting ratings and verified purchases. Reserve an independent temporal experiment using rolling-origin folds. Test Electronics transfer to the other 32 named categories and report Unknown separately. Report per-domain, equal-domain and review-weighted summaries. Freeze choices before the final test.

## Limitations and acceptance checks

| Limitation | Planned change | Acceptance check |
|---|---|---|
| Circular risk supervision | Separate labeling functions from model features and compare against the direct rule. | Audit target lineage and run a feature exclusion ablation. |
| KPI bypasses models | Use both saved model outputs in the primary KPI. | Perturb each prediction stream separately and verify the KPI response. |
| Split-specific normalization | Serialize train-fitted transforms. | A record scored alone and within a batch must agree within numerical tolerance. |
| Oversampling duplicates | Keep unique records and use one imbalance method per arm. | Report multiplicity, effective sample size and exposure by band. |
| Rebalanced test prior | Use natural test as primary and 40% five-star diagnostic separately. | Report both distributions and calibration. |
| Excluded middle and neutral reviews | Include all ratings and allow uncertainty. | Report coverage and abstention for every rating and sentiment slice. |
| Temporal leakage | Use strictly prior event histories and rolling time splits. | Adding future events must leave past features identical. |
| Lost rating order | Use five-level cumulative ordinal prediction. | Compare ordinal MAE, middle F1 and extreme errors with softmax. |
| Keyword sentiment | Use cross-fitted contextual predictions and a manually reviewed challenge set. | Compare lexical and contextual disagreement errors. |
| Truncated complex reviews | Use title and window pooling. | Measure performance and cost by length and mixed sentiment. |
| Unused recency weights | Explicitly compare disabled and fixed-date weighted loss. | Verify that changing training weights changes loss on a fixture. |
| Inconsistent aggregation | Use one keyed held-out cohort and shared formulas. | Assert one-to-one joins and reconcile denominators across reports. |
| Reproducibility | Freeze manifests, training artifacts, folds and versioned caches. | Rebuild IDs twice and verify hashes. Reject stale artifacts. |
| No independent authenticity validation | Collect independent evidence and report annotation agreement. | Withhold authenticity claims until the endpoint has suitable independent ground truth. |
| Cross-domain transfer | Train on Electronics first. Evaluate each of the other 32 named domains separately, plus Unknown when available. | Report overlap exclusions, sample sizes, per-domain and equal-domain and review-weighted scores. Separate zero-shot and adapted results. |
| Verified purchase override | Compare learned verification effect against the hard rule and a model omitting verification. | Report false positives and false negatives by verification status on independent labels. |
| Row-order alignment | Export review_id with predictions and use keyed joins. | Shuffling prediction rows must preserve all subgroup metrics. |
| Uncertainty and novelty | Use paired ablations, multiple seeds and product-level uncertainty. | Report point estimates, seed dispersion and paired 95% product-bootstrap intervals. |
