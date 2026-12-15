# TARIF 2.0 cache views

The [builder](../build_cache.py) prepares two views of the same Electronics reviews. The [architecture plan](architecture.md) explains the model sequence and the [manifest](v2-manifest.json) stores the settings. The [existing risk report](v2-risk-distribution.json) predates this sample. It cannot establish the distribution of the proposed 10M rows.

## Windows setup and safe checks

From F:\TARIF2.0, recreate the environment if needed with [requirements.txt](../requirements.txt).

~~~powershell
uv venv --python 3.13.15 .venv
uv pip install --python .venv/Scripts/python.exe --torch-backend cu128 -r requirements.txt
uv pip check --python .venv/Scripts/python.exe
~~~

These commands preview the configuration and test synthetic examples without opening the Electronics shards.

~~~powershell
.\.venv\Scripts\python.exe build_cache.py
.\.venv\Scripts\python.exe -m unittest discover -v
~~~

## Population and sampling

The read-only default input is F:\TARIF\cache_views\windows_run\dataset_parquet_reduced. Both kind=review and kind=metadata contain split partitions. The builder preserves those assignments. It rejects product overlap, duplicate product metadata, split conflicts and conflicting verification status. Supply --source to use an equivalent directory.

| Partition | Target reviews | Selection |
| --- | ---: | --- |
| train | 8,000,000 | Prioritize middle ratings and low exposure |
| val | 1,000,000 | Uniform hash sample from eligible validation reviews |
| test | 1,000,000 | Uniform hash sample from eligible test reviews |

The 10M target counts unique reviews across all three partitions. Both views reuse the same IDs. The in_pilot flag selects a deterministic 1M subset within training. Holdouts retain natural skew in expectation. No row is duplicated to fill a quota. If any partition falls short, inspect eligibility before revising the plan.

The snapshot includes 13 September 2023 UTC. Require user and parent product IDs, a valid timestamp, one of five integer stars, age 0 through 1,095 days and a nonblank body. The title is optional. The review ID hashes a JSON array of user ID, parent ASIN, ASIN, millisecond timestamp, rating, title and body with SHA-256. Preserve the source types and text for both views.

A training review gets priority if **any** condition holds.

- The review has 2 or 3 stars.
- Product metadata reports 1 to 10 ratings at the snapshot.
- The product has fewer than five strictly earlier reviews. Count valid history before the date-window and body filters. Simultaneous reviews share the same prior count.

Missing or nonpositive metadata counts remain unknown. Early history still protects newly reviewed products. Snapshot counts are for selection and auditing only. Exclude them from model inputs because they can include future events.

When priority rows exceed capacity, take one priority review per product before a second round, continuing until full. Seeded SHA-256 ordering breaks ties and fills any remaining capacity from other reviews. Seed 42 is fixed in the manifest. This policy favors product coverage and does not guarantee an exact middle-class share.

## Model inputs

**Satisfaction.** Keep the original stars, four Boolean targets for stars greater than 1 through 4, and label_3 values 0 for one star, 1 for two or three, and 2 for four or five. The training weight decays with a 180-day half-life and is normalized to the training mean. Evaluate holdouts without that weight. The product_fold column groups products into five folds for later prediction exports.

**Risk.** Compute histories from the source before joining selected IDs. The [risk rules](../v2_risk.py) produce a diagnostic score. Treat missing evidence as unknown. Helpful votes require evidence available at the scoring date. Without satisfaction predictions, sentiment mismatch and title contradiction remain unavailable. Do not use the score as independent authenticity ground truth.

For the complete view, supply one Parquet file keyed by review_id with model_id, provenance, excluded_fold, expected_stars, context_confidence, title_expected_stars, body_expected_stars, title_confidence and body_confidence. Training predictions must be out_of_fold with excluded_fold matching product_fold. Validation and test require held_out predictions. The builder checks uniqueness, membership coverage and declared provenance. Audit the actual training exclusions separately.

## Future build sequence

Run only after approval. The first command prepares satisfaction. Pause to inspect coverage and complete the approved satisfaction experiments before the second command. The prediction filename is illustrative.

~~~powershell
.\.venv\Scripts\python.exe build_cache.py --build satisfaction --run electronics_10m
~~~

~~~powershell
.\.venv\Scripts\python.exe build_cache.py --build risk --run electronics_10m --predictions .\predictions.parquet
~~~

Each view writes split=train, split=val and split=test Parquet folders plus manifest.json under cache_views/electronics_10m/satisfaction or cache_views/electronics_10m/risk. Existing destinations are protected. The risk build verifies the satisfaction plan, source hashes and output hashes before reuse.

Review the satisfaction manifest's coverage_columns and coverage together. Compare eligible and retained reviews and distinct products by split, star, exposure and early status. Product counts can overlap across groups. Review the risk score distribution and missing evidence before setting thresholds. Real capacity, runtime, scratch space and coverage remain unverified.
