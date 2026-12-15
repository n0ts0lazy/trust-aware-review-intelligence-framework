"""Regression checks for TARIF's event-time risk comparator."""

from copy import deepcopy
import unittest

import duckdb

from v2_risk import CONFIG, risk_features, score


def diagnostic(events, config=CONFIG):
    db = duckdb.connect()
    db.execute("""
        create table reviews(user_id varchar, parent_asin varchar, timestamp bigint,
            verified_purchase boolean, split varchar default 'train', asin varchar default 'a',
            title varchar default '', text varchar default repeat('sample ', 20),
            rating double default 3, helpful_vote int default 0)
    """)
    db.executemany(
        "insert into reviews (user_id,parent_asin,timestamp,verified_purchase) values (?, ?, ?, ?)",
        events,
    )
    result = score(risk_features(db.table("reviews"), config), config)
    records = [dict(zip(result.columns, row)) for row in result.fetchall()]
    return {record['review_id']: record for record in records}


class RiskChecks(unittest.TestCase):
    def test_event_order_and_duplicate_safety(self):
        original = [('a','p',100,False), ('b','p',100,True), ('a','q',200,True)]
        rows = diagnostic(original)
        extended = diagnostic([('a','p',300,False), original[0], *reversed(original)])
        self.assertEqual(len(extended), 4)
        for key, row in rows.items():
            self.assertEqual(row, extended[key])
            self.assertEqual(row['product_1d'], 0)
            self.assertIsNone(row['zero_helpful_points'])
            self.assertIsNone(row['sentiment_mismatch_points'])
        latest = next(row for row in extended.values() if row['event_ms']==300)
        self.assertEqual(latest['user_1h'], 2)
        self.assertEqual(latest['product_1d'], 2)
        self.assertEqual(latest['copy_points'], 6)
        self.assertTrue(latest['cross_author_copy'] and latest['cross_product_reuse'])

    def test_custom_bias(self):
        config = deepcopy(CONFIG)
        config['weights']['unverified'] = 3
        rows = diagnostic([('a','p',100,False), ('a','q',200,True)], config)
        scores = {r['verified_purchase']:r['custom_risk'] for r in rows.values()}
        self.assertAlmostEqual(scores[False], 3 / 19)
        self.assertAlmostEqual(scores[True], 3 / 19)

    def test_caps_and_optional_evidence(self):
        db = duckdb.connect()
        features = db.sql("""
            select false verified_purchase, 0 asof_helpful_vote, 30 vote_age_days,
                20 user_n, 1.0 dominant_share, 1 user_mean, 20 user_30d, 8 user_1h,
                30 product_1d, 0 product_prev29d, 1 product_mean, 5 rating,
                1 expected_stars, 0.9 context_confidence, true low_information,
                1 title_expected_stars, 5 body_expected_stars,
                0.9 title_confidence, 0.9 body_confidence,
                true near_duplicate, true cross_product_reuse, true cross_author_copy,
                2 peers, 2 shared_products, 0 event_ms
        """)
        result = score(features)
        row = dict(zip(result.columns, result.fetchall()[0]))
        for name, weight in CONFIG['weights'].items():
            self.assertEqual(row[name + '_points'], weight)
        self.assertEqual(row['evidence_points'], 19)
        self.assertEqual(row['custom_risk'], 1)
        early = features.project('* replace (29 as vote_age_days, 0.2 as title_confidence)')
        self.assertEqual(score(early).project('zero_helpful_points,title_contradiction_points').fetchall(),
                         [(None, None)])

    def test_network_requires_repeated_product_links(self):
        events = [(author, product, t + offset, True)
                  for t, product in [(100,'x'),(200,'y'),(300,'z')]
                  for offset, author in enumerate(['a','b','c'])]
        rows = diagnostic(events)
        last = next(r for r in rows.values() if r['event_ms']==302)
        self.assertEqual(last['reviewer_cluster_points'], 3)
        self.assertEqual(last['repeated_sync_points'], 3)
        self.assertEqual(last['copy_points'], 6)
        self.assertEqual(sum(r['repeated_sync_points'] for r in rows.values()), 6)

    def test_conflicting_metadata(self):
        with self.assertRaisesRegex(duckdb.Error, 'Conflicting records'):
            diagnostic([('a','p',100,False), ('a','p',100,True)])

    def test_near_duplicate_and_time_window(self):
        db = duckdb.connect()
        reviews = db.sql("""
            select 'train' split, 'p' parent_asin, 'a' asin, 'title' title,
                   true verified_purchase, 4 rating, author user_id, ms as timestamp,
                   'This adapter worked reliably with the original power supply and the included cable for my laptop every single day for six months ' || ending as text
            from (values ('a',100,'now'), ('b',200,'already'),
                         ('c',700000000,'here')) events(author,ms,ending)
        """)
        features = risk_features(reviews).order('event_ms')
        self.assertEqual(features.project('near_duplicate').fetchall(), [(False,), (True,), (False,)])
