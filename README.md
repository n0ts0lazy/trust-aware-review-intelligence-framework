# Trust Aware Review Intelligence Framework (TARIF 2.0)

TARIF 2.0 extends the research in [Trust-Aware Review Analysis (TARIF V1)](https://github.com/n0ts0lazy/trust-aware-review-analysis). Feedback from the ICICDA ’26 paper presentation helped shape the new features and experiments in this extension.

The original work studied customer satisfaction and review risk using Amazon reviews. A key challenge was recognizing 2- and 3-star reviews. This version asks whether modeling the order of all five star ratings improves performance in that middle range, especially for products with few ratings.

## What the extension adds

- **Review sampling.** The new sampling rules prioritize middle ratings, products with few ratings and early reviews in the training sample. Validation and test samples preserve the natural rating distribution in expectation.
- **Risk assessment.** The revised scoring rules cover 18 indicators with explicit impact weights and limits on related signals. Missing evidence stays unknown. A risk score alone cannot establish whether a review is authentic.
- **Satisfaction modeling.** Planned experiments will compare an ordinal five-star model with the original three-group approach and measure how well each recognizes middle ratings.
- **Evaluation across categories.** The plan expands evaluation beyond Electronics to test how well the models transfer to other product categories.

## Research status

The cache preparation and risk scoring code has passed synthetic tests locally. The proposed 10-million-review sample has yet to be built. V2 training and evaluation are pending, so no performance gains are claimed.

For the original notebooks and recorded results, see the [V1 repository](https://github.com/n0ts0lazy/trust-aware-review-analysis).

## Code and documentation

Start with the [architecture plan](doc/architecture.md) and [cache preparation guide](doc/cache-views.md). The [experiment manifest](doc/v2-manifest.json) records the settings for the [cache builder](build_cache.py) and [risk rules](v2_risk.py).

The [risk report script](v2_risk_report.py) produces the [aggregate comparison](doc/v2-risk-distribution.json) of the original and revised rules on a historical Electronics sample. The report contains no individual reviews.

Install the [dependencies](requirements.txt) following the Windows instructions in the guide. The synthetic tests run without the dataset. Review data, generated caches and the local Python environment are excluded from this repository.
