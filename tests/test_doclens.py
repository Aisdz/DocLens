"""Run from the repo root with python -m unittest discover -s tests."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from documents import clean_page, make_windows, read_benchmark, read_pdf
from retrieval import (DocLens, PassageIndex, first_pages, reciprocal_fusion,
                       evaluate, FEATURES)
from ranking import Ranker, pair_split, train_ranker, squad_sample
from resources import book_paths, SQUAD, MODEL_DIR


class SearchTests(unittest.TestCase):
    def test_boundaries(self):
        raw = "infor-\nmation\nretrieval"
        self.assertEqual(clean_page(raw), "information retrieval")
        pages = {"a": ["word " * 130, "ocean " * 31], "b": ["pen " * 21]}
        windows = make_windows(pages, 80, 20)
        self.assertEqual(windows.start.tolist(), [0, 60, 0, 0])
        self.assertEqual(windows.page.tolist(), [1, 1, 2, 1])
        self.assertEqual(windows.text.iloc[1].split(), ["word"] * 70)
        with self.assertRaises(ValueError):
            make_windows(pages, 50, 50)

    def test_distinct_pages_and_zero_scores(self):
        ids = first_pages(np.array([1., .9, .75, 0]), [("a",1),("a",1),("b",1),("b",2)], 3)
        self.assertEqual(ids.tolist(), [0, 2])
        fused = reciprocal_fusion(np.array([3., 2., 0]), np.array([0., 1., 0]))
        self.assertEqual(fused.argmax(), 1)
        self.assertEqual(fused[2], 0.)

    def test_metrics_and_scope(self):
        lens = DocLens()
        lens.index = PassageIndex(make_windows({"one":["orange " * 35], "two":["blue " * 40]}))
        self.assertEqual(lens.search("blue").iloc[0].book, "two")
        self.assertTrue(lens.search("blue", book="one").empty)
        self.assertTrue(lens.search("absentword").empty)
        with self.assertRaises(KeyError):
            lens.search("orange", book="missing")
        q = pd.DataFrame({"book":["two","one"], "page":[1,1], "topic":["a","b"],
                          "style":["direct"]*2, "question":["blue","blue"]})
        scores = evaluate(lens.index, q)
        self.assertEqual(scores["MRR@20"].mean(), .5)
        self.assertEqual(scores["Hit@3"].sum(), 2)

    def test_checkpoint_reproduces_scores(self):
        x = np.random.default_rng(10).normal(size=(10,6,len(FEATURES))).astype("f")
        x[:,0,0] += 3
        pairs = pair_split(x)
        self.assertEqual(int(pairs[1].sum()), 10)
        model, hist = train_ranker(pairs, pairs, epochs=2)
        self.assertEqual(len(hist), 2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ranker.pt"
            model.save(path)
            np.testing.assert_allclose(model.predict(pairs[0]), Ranker.restore(path).predict(pairs[0]))


class IntegrationTests(unittest.TestCase):
    @unittest.skipUnless(SQUAD.is_file(), "Run resources.py to fetch SQuAD first")
    def test_squad_split(self):
        train, val = squad_sample()
        for key in ["book", "text", "question"]:
            self.assertFalse(set(train[key]) & set(val[key]))
        self.assertEqual((len(train), len(val)), (1000, 200))

    @unittest.skipUnless(all(any((p/name).exists() for p in [Path("books"), Path("../books")])
                            for name in ["python.pdf","psychology.pdf","deep_learning.pdf"]),
                         "Book PDFs unavailable")
    def test_book_pages_and_switching(self):
        paths = {p.stem:p for p in book_paths()}
        raw = {k:read_pdf(v) for k,v in paths.items()}
        prompts = read_benchmark("data/questions.psv", raw)
        self.assertEqual(prompts.shape[0], 126)
        self.assertEqual(prompts.topic.nunique(), 42)
        lens = DocLens().load(paths["python"])
        self.assertEqual(set(lens.search("tuple").book), {"python"})
        lens.load(paths["psychology"])
        self.assertEqual(set(lens.search("working memory").book), {"psychology"})
        self.assertNotIn("python", lens.books)

    @unittest.skipUnless((MODEL_DIR / "model.safetensors").exists(), "Run resources.py first")
    def test_semantic_ranking(self):
        from retrieval import MiniLM
        vec = MiniLM().encode(["How do I stop a car?", "Press the brake to halt the vehicle.",
                               "The cake has a chocolate icing."], cache=False)
        np.testing.assert_allclose(np.linalg.norm(vec, axis=1), 1., atol=1e-5)
        self.assertGreater(vec[0] @ vec[1], vec[0] @ vec[2])
