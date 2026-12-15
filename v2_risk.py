"""TARIF V2 rule diagnostics on native Windows. No model or training dependencies."""

import argparse
from datetime import date
import json
import math
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "doc" / "v2-manifest.json"
CONFIG = json.loads(MANIFEST.read_text(encoding="utf-8"))["custom_risk"]


def legacy_score(rows):
    """Reconstruct the original rule from the archived cache feature schema."""
    legacy = CONFIG["legacy"]
    weights = legacy["weights"]
    points = [
        f"{weights['unverified']} * (not coalesce(verified_purchase, false))::int",
        f"{weights['zero_helpful']} * (coalesce(helpful_vote, 0) <= 0)::int",
        f"{weights['user_outlier']} * (user_review_count >= 2)::int",
        f"{weights['product_burst']} * (product_day_count >= 2)::int",
        f"{weights['extreme_rating']} * (rating_i in (1, 5))::int",
        f"""{weights['sentiment_mismatch']} * ((rating_bucket='high' and sentiment<0)
             or (rating_bucket='low' and sentiment>0))::int""",
    ]
    return rows.project(
        f"*, if(verified_purchase, 0, ({' + '.join(points)}) / {legacy['maximum']}) as legacy_risk"
    )


def risk_features(rows, config=CONFIG):
    """Use all earlier events in each split, independent of input order and row group."""
    minimum = config["thresholds"]["minimum_copy_chars"]
    cutoff = date.fromisoformat(config["snapshot_utc"])
    optional = ["asof_helpful_vote", "vote_age_days", "expected_stars", "context_confidence",
                "title_expected_stars", "body_expected_stars", "title_confidence", "body_confidence"]
    peer_ms = int(config["thresholds"]["peer_window_hours"] * 3600000)
    extra = ", ".join(
        name if name in rows.columns else f"null::double as {name}" for name in optional
    )
    # Hash the original payload once. Cache a compact history rather than windowing over text.
    events = rows.query("reviews", f"""
        with source as (
            select split, user_id, parent_asin, asin, timestamp as event_ms, rating,
                   verified_purchase, {extra},
                   sha256(to_json([user_id, parent_asin, asin, timestamp::varchar,
                                   rating::varchar, title, text])) as review_id,
                   trim(regexp_replace(lower(text), '\\s+', ' ', 'g')) as normalized
            from reviews
            where rating in (1,2,3,4,5) and timestamp >= 0
              and timestamp < epoch_ms(date '{cutoff}' + 1)
              and parent_asin is not null and user_id is not null and split is not null
        )
        select * from (
            select distinct *,
                   if(length(normalized) >= {minimum}, sha256(normalized), null) as fingerprint
            from source
        ) deduplicated
        qualify case when count(*) over (partition by review_id) > 1
                     then error('Conflicting records for the same review ID') else true end
    """)
    return events.query("events", f"""
        with events_once as materialized (select * from events),
        history as (
            select * exclude(normalized),
                case when length(normalized)>0 then
                    array_length(string_split(normalized,' ')) <= {config['thresholds']['max_generic_words']}
                    and regexp_full_match(normalized,
                        '(very |really |so )?(good|great|nice|excellent|awesome|bad|ok|perfect|terrible|amazing|love it|works|works well|as described|thank you)( product| item)?[!?. ]*')
                end as low_information,
                count(*) over user_history as user_n,
                avg(rating) over user_history as user_mean,
                greatest(avg((rating=1)::int) over user_history,
                         avg((rating=5)::int) over user_history) as dominant_share,
                avg(rating) over product_history as product_mean,
                count(*) over (partition by split,user_id order by event_ms
                    range between 3600000 preceding and 1 preceding) as user_1h,
                count(*) over (partition by split,user_id order by event_ms
                    range between 2592000000 preceding and 1 preceding) as user_30d,
                count(*) over (partition by split,parent_asin order by event_ms
                    range between 86400000 preceding and 1 preceding) as product_1d,
                count(*) over (partition by split,parent_asin order by event_ms
                    range between 2592000000 preceding and 86400001 preceding) as product_prev29d
            from events_once
            window user_history as (partition by split,user_id order by event_ms
                                    range between 7776000000 preceding and 1 preceding),
                   product_history as (partition by split,parent_asin order by event_ms
                                       range between 2592000000 preceding and 1 preceding)
        ), copies as (
            select split, review_id,
                (min(parent_asin) over author_text <> parent_asin or
                 max(parent_asin) over author_text <> parent_asin) as cross_product_reuse,
                (min(user_id) over product_text <> user_id or
                 max(user_id) over product_text <> user_id) as cross_author_copy
            from events_once where fingerprint is not null
            window author_text as (partition by split,user_id,fingerprint order by event_ms
                                   range between unbounded preceding and 1 preceding),
                   product_text as (partition by split,parent_asin,fingerprint order by event_ms
                                    range between unbounded preceding and 1 preceding)
        ), long_text as materialized (
            select split, review_id, parent_asin, user_id, event_ms, normalized,
                   unnest(['L'||left(normalized,24),'R'||right(normalized,24)]) as block_key
            from events_once where fingerprint is not null
        ), candidates as (
            select a.review_id, string_split(a.normalized,' ') as words_a,
                   string_split(b.normalized,' ') as words_b
            from long_text a join long_text b using(split,parent_asin,block_key)
            where a.user_id<>b.user_id and b.event_ms between a.event_ms-604800000 and a.event_ms-1
              and a.normalized<>b.normalized
        ), near_matches as (
            select distinct review_id from candidates
            where len(list_intersect(words_a,words_b)) >=
                  {config['thresholds']['similarity']} * list_unique(list_concat(words_a,words_b))
        ), activity as materialized (
            select split,review_id,parent_asin,user_id,event_ms from events_once
        ), prior_products as (
            select distinct a.split,a.review_id,a.parent_asin,a.event_ms,a.user_id,
                   b.parent_asin as prior_product,b.event_ms as prior_ms
            from activity a join activity b using(split,user_id)
            where b.parent_asin<>a.parent_asin
              and b.event_ms between a.event_ms-7776000000 and a.event_ms-1
        ), links as (
            select distinct a.review_id,a.prior_product,p.user_id as peer
            from prior_products a join activity p using(split,parent_asin)
            join activity b on b.split=a.split and b.parent_asin=a.prior_product and b.user_id=p.user_id
            where p.user_id<>a.user_id and p.event_ms between a.event_ms-{peer_ms} and a.event_ms-1
              and b.event_ms between a.event_ms-7776000000 and a.event_ms-1
              and abs(a.prior_ms-b.event_ms)<={peer_ms}
        ), link_counts as (
            select review_id, count(*) over(partition by review_id,prior_product) as peers,
                   count(*) over(partition by review_id,peer) as shared_products from links
        ), network as (
            select review_id,max(peers) as peers,max(shared_products) as shared_products
            from link_counts group by review_id
        )
        select history.* exclude(fingerprint),
            coalesce(peers,0) as peers,coalesce(shared_products,0) as shared_products,
            if(fingerprint is null,null,near_matches.review_id is not null) as near_duplicate,
            if(fingerprint is null, null, coalesce(cross_product_reuse,false)) as cross_product_reuse,
            if(fingerprint is null, null, coalesce(cross_author_copy,false)) as cross_author_copy
        from history left join copies using(split,review_id)
        left join near_matches using(review_id)
        left join network using(review_id)
    """)


def score(features, config=CONFIG):
    """Rescore materialized features without rescanning review history."""
    weights = config["weights"]
    caps = config["caps"]
    gates = config["thresholds"]
    multiplier = config["verified_multiplier"]
    maximum = config["maximum"]
    half_life = config["half_life_days"]
    if not 0 <= multiplier <= 1 or maximum <= 0 or half_life <= 0:
        raise ValueError("Invalid verification multiplier, maximum or half-life")
    if any(not math.isfinite(v) or v < 0 for v in [
        *weights.values(), *caps.values(), *gates.values(), maximum, half_life
    ]):
        raise ValueError("Risk parameters must be finite and nonnegative")
    signals = {
        "unverified": "not verified_purchase",
        "zero_helpful": f"case when vote_age_days >= {gates['minimum_vote_age_days']} then asof_helpful_vote=0 end",
        "reviewer_bias": f"case when user_n >= {gates['minimum_prior_reviews']} then dominant_share >= {gates['dominant_share']} end",
        "behavior_shift": f"case when user_n >= {gates['minimum_prior_reviews']} then abs(rating-user_mean) >= {gates['shift_gap']} end",
        "product_deviation": f"""case when product_1d+product_prev29d >= {gates['minimum_product_history']}
            then abs(rating-product_mean) >= {gates['product_gap']} end""",
        "reviewer_cluster": f"peers >= {gates['cluster_peers']}",
        "repeated_sync": f"shared_products >= {gates['sync_prior_products']}",
        "near_duplicate": "near_duplicate",
        "low_information": "low_information",
        "title_contradiction": f"""case when title_confidence between {gates['context_min_confidence']} and 1
            and body_confidence between {gates['context_min_confidence']} and 1
            and title_expected_stars between 1 and 5 and body_expected_stars between 1 and 5
            then (title_expected_stars<=2 and body_expected_stars>=4)
              or (body_expected_stars<=2 and title_expected_stars>=4) end""",
        "user_outlier": f"user_30d >= {gates['user_reviews_30d']}",
        "product_burst": f"product_1d >= {gates['product_reviews_1d']}",
        "extreme_rating": "rating in (1,5)",
        "sentiment_mismatch": f"""case when expected_stars between 1 and 5
            and context_confidence between {gates['context_min_confidence']} and 1
            then abs(rating - expected_stars) >= {gates['context_gap_stars']} end""",
        "rapid_posting": f"user_1h >= {gates['user_reviews_1h']}",
        "cross_product_reuse": "cross_product_reuse",
        "cross_author_copy": "cross_author_copy",
        "burst_acceleration": f"""product_1d >= {gates['product_reviews_1d']}
            and product_1d >= {gates['daily_rate_multiplier']} * greatest(1,product_prev29d/29.0)""",
    }
    if signals.keys() != weights.keys():
        raise ValueError("Signal names and configured weights differ")
    points = ", ".join(
        f"({expr})::int * {weights[name]} as {name}_points" for name, expr in signals.items()
    )
    available = " + ".join(f"({name}_points is not null)::int" for name in signals)
    grouped = []
    members = []
    for family, names in config["families"].items():
        members.extend(names)
        subtotal = " + ".join(f"coalesce({name}_points,0)" for name in names)
        grouped.append(f"least({caps[family]}, {subtotal}) as {family}_points")
    if sorted(members) != sorted(weights) or sum(caps.values()) < maximum:
        raise ValueError("Each signal must appear once and the caps must cover the maximum")
    total = " + ".join(f"{family}_points" for family in config["families"])
    snapshot = date.fromisoformat(config["snapshot_utc"])
    return features.query("features", f"""
        with contributions as (select *, {points} from features),
        capped as (
            select *, {available} as available_signals,
                {', '.join(grouped)},
                if(verified_purchase,{multiplier},1.0) as trust_multiplier,
                exp(-ln(2) * (date '{snapshot}' - epoch_ms(event_ms)::date) / {half_life}) as sample_weight
            from contributions
        )
        select *, {total} as evidence_points,
            least(1.0, evidence_points * trust_multiplier / {maximum}) as custom_risk
        from capped
    """)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize rule signals on Windows training Parquet")
    parser.add_argument("parquet", help="Training shard or glob, with split column or split=train path")
    args = parser.parse_args()
    reviews = duckdb.read_parquet(args.parquet, hive_partitioning=True).filter("split='train'")
    result = score(risk_features(reviews))
    summary = result.aggregate("""
        count(*) as reviews, avg(custom_risk) as mean_score,
        avg(available_signals) as mean_available_signals,
        countif(copy_points>0) as reuse_flags, countif(rapid_posting_points>0) as rapid_flags
    """)
    print(json.dumps(dict(zip(summary.columns, summary.fetchall()[0])), indent=2))
