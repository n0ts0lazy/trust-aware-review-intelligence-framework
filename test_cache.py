from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import duckdb

from build_cache import PLAN, SPLITS, build


class CacheTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.plan = dict(PLAN, targets=dict(train=10, val=4, test=4), pilot_train=3,
                         early_prior_count=1)
        for split in SPLITS:
            for kind in ['review','metadata']:
                folder = self.root / f"kind={kind}" / f"split={split}"
                folder.mkdir(parents=True)
                if kind == 'review':
                    query = f"""select 'u'||i user_id, '{split}'||if(i<2,'rare','big') parent_asin,
                        'variant{split}' asin, 'headline' title,'review '||i as text,
                        if(i<2,5,1+i%5)::double rating,true verified_purchase,
                        epoch_ms(date '2023-07-01')+i as timestamp from range(17) r(i)"""
                else:
                    query = f"""select '{split}rare' parent_asin,2 rating_number
                                union all select '{split}big',100"""
                duckdb.sql(query).write_parquet(str(folder/'generated.parquet'))

    def test_views(self):
        sat = self.root/'satisfaction'
        build(self.root,sat,self.plan)
        rows = duckdb.read_parquet(str(sat/'split=train/*.parquet'))
        self.assertEqual(rows.aggregate("countif(exposure='low'),countif(middle),countif(in_pilot)").fetchall(),
                         [(2,6,3)])
        build(self.root,self.root/'risk',self.plan,sat)
        risk = duckdb.read_parquet(str(self.root/'risk/split=*/*.parquet'))
        self.assertEqual(risk.aggregate("count(*),count(distinct review_id),count(sentiment_mismatch_points)").fetchall(),
                         [(18,18,0)])
        with self.assertRaises(FileExistsError):
            build(self.root,sat,self.plan)

    def test_shortage(self):
        with self.assertRaisesRegex(ValueError,'eligible'):
            build(self.root,self.root/'short',PLAN)
        self.assertFalse((self.root/'short').exists())

    def test_prediction_provenance_and_replay(self):
        sat = self.root / 'sat'
        build(self.root, sat, self.plan)
        build(self.root, self.root / 'repeat', self.plan)
        def members(folder):
            return duckdb.read_parquet(str(folder/'split=*/*.parquet'), hive_partitioning=True)
        rows = members(sat)
        self.assertEqual(rows.project('review_id,in_pilot').order('review_id').fetchall(),
                         members(self.root/'repeat').project('review_id,in_pilot').order('review_id').fetchall())
        for valid in (False, True):
            path = self.root / f'pred-{valid}.parquet'
            rows.project(f"""review_id, 'test' model_id, product_fold+{int(not valid)} excluded_fold,
                if(split='train','out_of_fold','held_out') provenance,
                1 expected_stars,1 context_confidence,1 title_expected_stars,5 body_expected_stars,
                1 title_confidence,1 body_confidence""").write_parquet(str(path))
            if valid:
                build(self.root, self.root/'joined', self.plan, sat, path)
                self.assertEqual(members(self.root/'joined').aggregate('sum(title_contradiction_points)').fetchall(), [(18,)])
            else:
                with self.assertRaisesRegex(ValueError, 'provenance'):
                    build(self.root, self.root/'joined', self.plan, sat, path)

    def test_product_leakage(self):
        folder = self.root / 'kind=review/split=test'
        duckdb.read_parquet(str(self.root/'kind=review/split=train/*.parquet'),
                            hive_partitioning=False).write_parquet(str(folder/'overlap.parquet'))
        with self.assertRaisesRegex(ValueError, 'Conflicting|overlaps'):
            build(self.root, self.root/'invalid', self.plan)
