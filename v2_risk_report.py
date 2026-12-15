"""Rebuild the paired, training-only risk distribution report without fitting models."""

from copy import deepcopy
import json

import duckdb

from v2_risk import CONFIG, ROOT, legacy_score, risk_features, score


def previous_config():
    # Old uncapped terms are grouped into families capped at their original sums.
    config = deepcopy(CONFIG)
    old = CONFIG["previous_diagnostic"]
    config["weights"] = {key: old["weights"].get(key, 0) for key in CONFIG["weights"]}
    config["caps"] = dict(old["caps"], trust=5, content=3)
    config["verified_multiplier"] = old["verified_multiplier"]
    config["maximum"] = old["maximum"]
    return config


def distribution(db, table, column):
    row = db.execute(f"""
        select count(*), avg({column}), quantile_disc({column},[0.5,0.9,0.95,0.99,0.999]),
               max({column}),countif({column}=0)
        from {table}
    """).fetchall()[0]
    histogram = db.execute(f"""
        select {column}, count(*) from {table} group by 1 order by 1
    """).fetchall()
    return dict(rows=row[0], mean=row[1], median_p90_p95_p99_p999=row[2],
                maximum=row[3], zeros=row[4], score_and_count=histogram)


def report():
    db = duckdb.connect()
    db.execute("set threads=8")
    db.execute("set memory_limit='16GB'")
    db.execute("set temp_directory='spark_tmp/risk_spill'")
    root = ROOT.parent / "TARIF/cache_views/windows_run"
    rows = db.read_parquet(str(root / "dataset_parquet_reduced/kind=review/split=train/*.parquet"),
                           hive_partitioning=True)
    window = rows.filter("""timestamp >= epoch_ms(date '2022-10-01'-90)
                            and timestamp < epoch_ms(date '2023-01-01')""")
    features = risk_features(window).filter("event_ms >= epoch_ms(date '2022-10-01')")
    features.create("features")
    score(db.table("features")).create("current_scores")
    score(db.table("features"), previous_config()).project(
        "review_id,custom_risk as previous_score,evidence_points as previous_points"
    ).create("previous_scores")
    db.execute("""create view paired as
        select * from current_scores join previous_scores using(review_id)""")
    count, unique = db.execute("select count(*),count(distinct review_id) from paired").fetchall()[0]
    if count != unique or count != db.table("features").count("*").fetchall()[0][0]:
        raise ValueError("One-to-one alignment failed")
    result = {
        "population": "Electronics train only, 2022 Q4 UTC, all eligible ratings. History starts 2022-07-03. Exact reuse is bounded by this start date. No inference. Scores are rule outputs, not probabilities.",
        "comparison": "Previous 10-signal diagnostic and revised 18-signal rule on identical IDs. Both lack timestamped votes and contextual predictions.",
        "previous": distribution(db, "paired", "previous_score"),
        "revised": distribution(db, "paired", "custom_risk"),
        "raw_points": distribution(db, "paired", "evidence_points"),
        "previous_raw_points": distribution(db, "paired", "previous_points"),
        "signals": {},
    }
    for name, weight in CONFIG["weights"].items():
        available, fired = db.execute(f"""
            select count({name}_points),coalesce(countif({name}_points>0),0) from paired
        """).fetchall()[0]
        result["signals"][name] = dict(weight=weight, available=available, fired=fired)
    result["by_verified"] = db.execute("""
        select verified_purchase, count(*),avg(previous_score),avg(custom_risk)
        from paired group by 1 order by 1
    """).fetchall()
    result["paired_changes"] = dict(zip(["lower","equal","higher"], db.execute("""
        select countif(custom_risk<previous_score),countif(custom_risk=previous_score),
               countif(custom_risk>previous_score) from paired
    """).fetchall()[0]))
    # V1 has seconds and a truncated body. Reject ambiguous matches on either side.
    risk = db.read_parquet(str(root / "cache_views/fake_ft_v2_5m/split=train/*.parquet"))
    legacy_score(risk).create_view("legacy")
    window.create_view("raw_reviews")
    db.execute("""
        create table matched as
        with ids as (
            select distinct sha256(to_json([user_id,parent_asin,asin,timestamp::varchar,
                       rating::varchar,title,text])) review_id,
                   user_id,parent_asin,asin,timestamp//1000 ts_seconds,rating,left(text,2048) body
            from raw_reviews where timestamp >= epoch_ms(date '2022-10-01')
        ), unique_ids as (
            select * from ids qualify count(*) over
                (partition by user_id,parent_asin,asin,ts_seconds,rating,body)=1
        ), original as (
            select user_id,parent_asin,asin,ts_seconds,rating,text as body,min(legacy_risk) as v1
            from legacy where ts_seconds >= epoch(date '2022-10-01')
              and ts_seconds < epoch(date '2023-01-01')
            group by all having min(legacy_risk)=max(legacy_risk)
        )
        select review_id,v1,custom_risk from unique_ids
        join original using(user_id,parent_asin,asin,ts_seconds,rating,body)
        join paired using(review_id)
    """)
    result["legacy_subset"] = {
        "population": "Distinct unambiguous overlap with the reconstructed Windows V1 risk training cache. Selection, snapshot votes and historical feature construction differ. Descriptive only.",
        "v1": distribution(db, "matched", "v1"),
        "revised": distribution(db, "matched", "custom_risk"),
    }
    path = ROOT / CONFIG["distribution_report"]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False, default=float) + "\n", encoding="utf8")
    tmp.replace(path)


if __name__ == "__main__":
    report()
