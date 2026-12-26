"""Sparse and dense retrieval, reciprocal rank fusion, and evaluation."""
import re
import time
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, ENGLISH_STOP_WORDS

from documents import CACHE, read_pdf, make_windows
from resources import MODEL_DIR, REVISION

WORD = re.compile(r"[a-z][a-z0-9_]+|\d+(?:\.\d+)?")
FEATURES = ["MiniLM cosine", "TF-IDF cosine", "BM25 per term", "Word coverage",
            "Bigram coverage", "IDF coverage", "Rare term match", "Cosine × coverage"]


def tokens(text):
    return [w for w in WORD.findall(text.lower()) if w not in ENGLISH_STOP_WORDS]


class MiniLM:
    """Frozen sentence encoder with mean pooling and a content-keyed disk cache."""
    def __init__(self, batch_size=16):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(MODEL_DIR), local_files_only=True,
                                              use_safetensors=True).eval().cpu()
        self.model.requires_grad_(False)
        self.batch_size = batch_size

    def encode(self, texts, cache=True):
        torch = self.torch
        texts = list(texts)
        key = hashlib.sha256((REVISION + "-mean256-" + "\0".join(texts)).encode()).hexdigest()
        path = CACHE / f"{key}.npy"
        if cache and path.is_file():
            vec = np.load(path, allow_pickle=False)
            if vec.shape == (len(texts), 384) and np.isfinite(vec).all():
                return vec
        if cache and len(texts) > 1024:
            # Resume long CPU jobs from completed blocks after an interruption.
            blocks = []
            for left in range(0, len(texts), 1024):
                blocks.append(self.encode(texts[left:left + 1024]))
                print(f"Encoded {min(left + 1024, len(texts)):,} of {len(texts):,} passages", flush=True)
            vectors = np.vstack(blocks)
            np.save(path, vectors)
            return vectors
        # Similar lengths in a batch cut the cost of padding on the CPU.
        order = np.argsort([len(t) for t in texts], kind="stable")
        vectors = np.empty((len(texts), 384), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, len(order), self.batch_size):
                ids = order[i:i + self.batch_size]
                x = self.tokenizer([texts[j] for j in ids], padding=True,
                                   truncation=True, max_length=256, return_tensors="pt")
                states = self.model(**x).last_hidden_state
                mask = x["attention_mask"].unsqueeze(-1)
                pooled = (states * mask).sum(1) / mask.sum(1).clamp(min=1)
                vectors[ids] = torch.nn.functional.normalize(pooled, dim=1).numpy()
        if cache:
            tmp = path.with_suffix(".part.npy")
            np.save(tmp, vectors)
            tmp.replace(path)
        return vectors


def reciprocal_fusion(*score_arrays, k=30):
    """Only positive evidence votes. Scores are for ordering, not probabilities."""
    fused = np.zeros(len(score_arrays[0]), dtype=np.float32)
    for scores in score_arrays:
        order = np.argsort(-scores, kind="stable")
        order = order[scores[order] > 0]
        fused[order] += 1.0 / (k + 1 + np.arange(len(order)))
    return fused


def first_pages(scores, keys, depth):
    """Highest-scoring window per (book, page), in descending order."""
    result, seen = [], set()
    if depth < 1:
        return np.array([], dtype=int)
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] <= 0:
            break
        if keys[i] not in seen:
            result.append(i)
            seen.add(keys[i])
            if len(result) == depth:
                break
    return np.asarray(result, dtype=int)


class PassageIndex:
    def __init__(self, windows, encoder=None, k1=1.5, b=0.75):
        self.frame = windows.reset_index(drop=True)
        self.keys = list(zip(self.frame.book, self.frame.page))
        self.texts = self.frame.text.tolist()
        self.encoder = encoder
        self.vectorizer = CountVectorizer(analyzer=tokens, dtype=np.float32)
        counts = self.vectorizer.fit_transform(self.texts)
        self.tf = TfidfTransformer(sublinear_tf=True)
        self.matrix = self.tf.fit_transform(counts).tocsr()
        # BM25 saturation and length correction, only at nonzero entries.
        n = counts.shape[0]
        df = np.asarray(counts.getnnz(axis=0))
        self.idf = np.log1p((n - df + .5) / (df + .5))
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        correction = k1 * (1 - b + b * lengths / lengths.mean())
        bm = counts.copy()
        bm.data = ((k1 + 1) * bm.data * self.idf[bm.indices] /
                   (bm.data + np.repeat(correction, np.diff(bm.indptr)))).astype(np.float32)
        self.bm = bm.tocsr()
        if encoder is not None:
            self.embeddings = encoder.encode(self.texts)

    def scores(self, question, query_vec=None):
        counts = self.vectorizer.transform([question])
        tfidf = (self.matrix @ self.tf.transform(counts).T).toarray().ravel()
        counts.data.fill(1)
        bm25 = (self.bm @ counts.T).toarray().ravel()
        scores = {"TF-IDF": tfidf, "BM25": bm25}
        if self.encoder is not None:
            if query_vec is None:
                query_vec = self.encoder.encode([question], cache=False)[0]
            dense = self.embeddings @ query_vec
            scores["MiniLM"] = dense
            scores["Hybrid"] = reciprocal_fusion(bm25, dense)
        return scores

    def features(self, question, scores, ids):
        """Use only information available at search time. No book or page labels."""
        words = tokens(question)
        qset, qpairs = set(words), set(zip(words, words[1:]))
        vocab = self.vectorizer.vocabulary_
        weights = {w: self.idf[vocab[w]] for w in qset if w in vocab}
        total = sum(weights.values()) or 1
        peak = max(weights.values(), default=1)
        result = []
        for i in ids:
            doc = tokens(self.texts[i])
            overlap = qset.intersection(doc)
            coverage = len(overlap) / max(1, len(qset))
            pairs = len(qpairs.intersection(zip(doc, doc[1:]))) / max(1, len(qpairs))
            matched = [weights[w] for w in overlap]
            dense = scores["MiniLM"][i]
            result.append([dense, scores["TF-IDF"][i], scores["BM25"][i] / max(1, len(qset)),
                           coverage, pairs, sum(matched) / total, max(matched, default=0) / peak,
                           dense * coverage])
        return np.asarray(result, dtype=np.float32).reshape(-1, len(FEATURES))

    def rank(self, question, rankers=None, scope=None, depth=20, query_vec=None):
        """Search one book or all books, with one shared index and fixed IDF."""
        if scope is not None and scope not in self.frame.book.values:
            raise KeyError(f"Unknown collection: {scope}")
        scores = self.scores(question, query_vec)
        keep = None if scope is None else self.frame.book.to_numpy() == scope
        rankings = {}
        for name, vec in scores.items():
            scoped = vec if keep is None else np.where(keep, vec, 0)
            ids = first_pages(scoped, self.keys, depth)
            rankings[name] = (ids, vec[ids])
        if rankers:
            ids = rankings["Hybrid"][0]
            x = self.features(question, scores, ids)
            for name, ranker in rankers.items():
                pred = ranker.predict(x) if len(x) else np.empty(0)
                order = np.argsort(-pred, kind="stable")
                rankings[name] = (ids[order], pred[order])
        return rankings


class DocLens:
    """Keep the ranker and encoder unchanged when replacing a collection."""
    def __init__(self, encoder=None, ranker=None):
        if ranker is not None and encoder is None:
            raise ValueError("Neural re-ranking requires the matching encoder")
        self.encoder, self.ranker = encoder, ranker
        self.books = {}
        self.index = None

    def load(self, paths, replace=True):
        if isinstance(paths, (str, Path)):
            p = Path(paths)
            paths = sorted(p.glob("*.pdf")) if p.is_dir() else [p]
        paths = list(map(Path, paths))
        if not paths or len({p.stem for p in paths}) != len(paths):
            raise ValueError("Supply PDFs with distinct file names")
        new = {} if replace else self.books.copy()
        for path in paths:
            new[path.stem] = read_pdf(path)
        idx = PassageIndex(make_windows(new), self.encoder)
        self.books, self.index = new, idx
        return self

    def search(self, question, book=None, top=3, method=None):
        if self.index is None:
            raise ValueError("Load at least one PDF before searching")
        if not question.strip() or top < 1:
            raise ValueError("Provide a question and a positive number of results")
        rankers = {"Neural": self.ranker} if self.ranker is not None else {}
        rankings = self.index.rank(question, rankers, book, max(top, 20))
        name = method or next(reversed(rankings))
        ids, scores = rankings[name]
        frame = self.index.frame.iloc[ids[:top]][["book", "page", "text"]].copy()
        frame.insert(2, "score", scores[:top])
        return frame.reset_index(drop=True)


def evaluate(index, questions, rankers=None, within_book=False):
    """Measure retrieval of one designated PDF page. No query labels in ranking."""
    queries = questions.question.tolist()
    qvec = index.encoder.encode(queries) if index.encoder is not None else [None] * len(queries)
    rows = []
    for r, vector in zip(questions.itertuples(index=False), qvec):
        rankings = index.rank(r.question, rankers, r.book if within_book else None, 20, vector)
        for name, (ids, _) in rankings.items():
            hits = [index.keys[j] for j in ids]
            key = (r.book, r.page)
            pos = hits.index(key) + 1 if key in hits else 0
            first = hits[0] if hits else ("none", 0)
            rows.append((r.topic, r.style, r.question, r.book, r.page, name,
                         first[0], first[1], pos, int(pos == 1), int(0 < pos <= 3),
                         int(0 < pos <= 5), 1 / pos if pos else 0., int(pos > 0)))
    return pd.DataFrame(rows, columns=["topic", "style", "question", "book", "page", "method",
                                      "first_book", "first_page", "rank", "Hit@1", "Hit@3",
                                      "Hit@5", "MRR@20", "Hit@20"])


METRICS = ["Hit@1", "Hit@3", "Hit@5", "MRR@20", "Hit@20"]


def summary(results, by="method"):
    return results.groupby(by, sort=False)[METRICS].mean()
