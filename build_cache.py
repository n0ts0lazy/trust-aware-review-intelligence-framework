"""Native Windows V2 cache builder. With no --build flag, print the plan only."""

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from v2_risk import ROOT, MANIFEST, CONFIG, risk_features, score

PLAN = json.loads(MANIFEST.read_text(encoding="utf8"))["cache_plan"]
SOURCE = ROOT.parent / "TARIF/cache_views/windows_run/dataset_parquet_reduced"
SPLITS = ("train", "val", "test")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(db, query, message):
    if db.execute(query).fetchall()[0][0]:
        raise ValueError(message)


def make_pool(db, plan):
    """Keep full prior history for exposure counts, then apply text and date eligibility."""
    snapshot = date.fromisoformat(plan["snapshot_utc"])
    db.execute(f"""
        create table history as
        select distinct split, user_id, parent_asin, asin, timestamp, rating, title, text,
               verified_purchase,
               sha256(to_json([user_id,parent_asin,asin,timestamp::varchar,
                               rating::varchar,title,text])) as review_id
        from reviews
        where rating in (1,2,3,4,5) and timestamp >= 0
          and timestamp < epoch_ms(date '{snapshot}'+1)
          and user_id is not null and parent_asin is not null
    """)
    check(db, "select count(*)<>count(distinct review_id) from history",
          "Conflicting split or verification status for a review")
    check(db, """select exists(select parent_asin from history group by 1
                 having count(distinct split)>1)""", "Product overlaps splits")
    check(db, """select exists(select parent_asin from products group by 1 having count(*)>1)
                 or exists(select 1 from history join products using(parent_asin)
                           where history.split <> products.split)""", "Invalid metadata assignment")
    db.execute(f"""
        create table pool as
        with exposures as (
            select review_id, parent_asin, split, rating, timestamp,
                   count(*) over(partition by parent_asin order by timestamp
                       range between unbounded preceding and 1 preceding) as prior_reviews
            from history
        )
        select e.*, p.rating_number as snapshot_rating_count,
               case when p.rating_number is null or p.rating_number<=0 then 'unknown'
                    when p.rating_number <= {plan['low_rating_count']} then 'low'
                    else 'established' end as exposure,
               prior_reviews < {plan['early_prior_count']} as early,
               e.rating in (2,3) as middle,
               (middle or early or exposure='low') as priority,
               sha256('{plan['seed']}:' || e.review_id) as shuffle_key,
               date '{snapshot}' - epoch_ms(e.timestamp)::date as age_days
        from exposures e join history h using(review_id)
        left join products p on e.parent_asin=p.parent_asin
        where age_days <= {plan['window_days']} and nullif(trim(h.text),'') is not null
    """)


def select_ids(db, plan):
    for split in SPLITS:
        n = db.execute("select count(*) from pool where split=?", [split]).fetchall()[0][0]
        if n < plan['targets'][split]:
            raise ValueError(f"{split} has only {n:,} eligible reviews. Refusing to duplicate rows.")
    if not 0 < plan['pilot_train'] <= plan['targets']['train']:
        raise ValueError("Invalid nested pilot size")
    db.execute(f"""
        create table selected as
        with ranked as (
            select *, row_number() over(partition by parent_asin,priority order by shuffle_key)
                      as product_rank
            from pool
        ), ordered as (
            select *, row_number() over(partition by split order by
                case when split='train' and priority then product_rank end nulls last,
                shuffle_key) as sample_rank
            from ranked
        )
        select * exclude(product_rank,shuffle_key),
               split='train' and row_number() over(partition by split order by
                   sha256('pilot:' || shuffle_key)) <= {plan['pilot_train']} as in_pilot
        from ordered
        where sample_rank <= case split when 'train' then {plan['targets']['train']}
            when 'val' then {plan['targets']['val']} when 'test' then {plan['targets']['test']} end
    """)


def satisfaction(db, plan):
    make_pool(db, plan)
    select_ids(db, plan)
    return db.sql(f"""
        with examples as (
            select s.*, h.user_id,h.asin,h.title,h.text,h.verified_purchase,
                   'Electronics' as domain, s.rating::int as stars,
                   case when s.rating=1 then 0 when s.middle then 1 else 2 end as label_3,
                   [s.rating>1,s.rating>2,s.rating>3,s.rating>4] as ordinal_targets,
                   exp(-s.age_days*ln(2)/{plan['half_life_days']}) as decay,
                   hash(s.parent_asin)%5 as product_fold
            from selected s join history h using(review_id)
        )
        select * exclude(decay), decay/avg(decay) filter(split='train') over() as sample_weight
        from examples
    """)


def risk(db, parent, predictions):
    """Compute histories before joining selected IDs. Optional text evidence must be cross-fitted."""
    db.read_parquet(str(parent/"split=*/*.parquet"), hive_partitioning=True).create_view("members")
    check(db, "select count(*)<>count(distinct review_id) from members", "Duplicate members")
    features = risk_features(db.table("reviews"))
    features.create_view("all_features")
    db.execute("""create table chosen as select f.*,m.in_pilot,m.product_fold
                  from all_features f join members m using(review_id,split)""")
    check(db, "select (select count(*) from chosen)<>(select count(*) from members)",
          "Missing risk history for selected IDs")
    if predictions:
        db.read_parquet(str(predictions)).create_view("pred")
        check(db, """select count(*)<>count(distinct review_id) from pred""", "Duplicate predictions")
        check(db, """select exists(select 1 from members m left join pred p using(review_id)
            where p.model_id is null or (m.split='train' and p.excluded_fold is distinct from m.product_fold)
               or (m.split<>'train' and p.provenance is distinct from 'held_out')
               or (m.split='train' and p.provenance is distinct from 'out_of_fold'))""",
              "Missing or incompatible prediction provenance")
        db.execute("""update chosen as c set expected_stars=p.expected_stars,
            context_confidence=p.context_confidence,title_expected_stars=p.title_expected_stars,
            body_expected_stars=p.body_expected_stars,title_confidence=p.title_confidence,
            body_confidence=p.body_confidence from pred p where c.review_id=p.review_id""")
    return score(db.table("chosen"))


def build(source, destination, plan, parent=None, predictions=None):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        work = Path(temp)
        output = work / "ready"
        output.mkdir()
        with duckdb.connect(str(work/"build.db")) as db:
            db.execute("set threads=8")
            db.execute("set memory_limit='16GB'")
            db.execute("set preserve_insertion_order=false")
            sources = {}
            for kind, table in [('review','reviews'),('metadata','products')]:
                files = sorted((source/f"kind={kind}").glob("split=*/*.parquet"))
                if not files:
                    raise FileNotFoundError(kind)
                sources.update({str(f.relative_to(source)):checksum(f) for f in files})
                db.read_parquet([str(f) for f in files], hive_partitioning=True).create_view(table)
            info = dict(plan=plan, source_sha256=sources, duckdb=duckdb.__version__,
                        config_sha256=checksum(MANIFEST), builder_sha256=checksum(Path(__file__)))
            if parent:
                baseline = json.loads((parent/"manifest.json").read_text())
                if baseline["source_sha256"] != sources or baseline["plan"] != plan:
                    raise ValueError("Satisfaction source or plan changed")
                if baseline["files"] != fingerprints(parent):
                    raise ValueError("Satisfaction cache integrity failure")
                info.update(parent_sha256=checksum(parent/"manifest.json"),
                            risk_code_sha256=checksum(ROOT/"v2_risk.py"),
                            predictions_sha256=checksum(predictions) if predictions else None)
                examples = risk(db, parent, predictions)
            else:
                examples = satisfaction(db, plan)
                info["coverage_columns"] = ["split","rating","exposure","early","eligible",
                                            "selected","eligible_products","selected_products"]
                info["coverage"] = db.sql("""select p.split,p.rating,p.exposure,p.early,
                    count(*),count(s.review_id),count(distinct p.parent_asin),
                    count(distinct s.parent_asin) from pool p left join selected s using(review_id)
                    group by all order by 1,2,3,4""").fetchall()
            examples.write_parquet(str(output/"data"), partition_by=["split"], compression="zstd")
            saved = db.read_parquet(str(output/"data/split=*/*.parquet"), hive_partitioning=True)
            saved.create_view("saved")
            counts = dict(db.sql("select split,count(*) from saved group by split").fetchall())
            if counts != plan["targets"]:
                raise ValueError(f"Incomplete output {counts}")
            check(db, f"""select count(*)<>count(distinct review_id) or
                  countif(in_pilot)<>{plan['pilot_train']} from saved""", "Invalid IDs or pilot")
            info["counts"] = counts
            info["files"] = fingerprints(output/"data")
            (output/"data"/"manifest.json").write_text(json.dumps(info,indent=2), encoding="utf8")
            del examples, saved
        (output/"data").rename(destination)


def fingerprints(directory):
    return {str(f.relative_to(directory)):checksum(f) for f in sorted(directory.glob("split=*/*.parquet"))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", choices=["satisfaction","risk"])
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--run", default="electronics_10m")
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    if not args.build:
        print(json.dumps(PLAN,indent=2))
    else:
        if not args.run.replace("_","").isalnum():
            parser.error("Use a simple run name")
        if args.predictions and args.build != "risk":
            parser.error("Predictions belong to the risk view")
        run = ROOT / "cache_views" / args.run
        build(args.source, run/args.build, PLAN,
              run/"satisfaction" if args.build=="risk" else None, args.predictions)
