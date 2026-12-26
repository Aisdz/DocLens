"""Learn how to combine relevance signals on external questions, then freeze."""
import copy
import re
import random
import torch
import numpy as np
import pandas as pd
from torch import nn
from sklearn.metrics import confusion_matrix, f1_score
from resources import SQUAD, REVISION
from retrieval import FEATURES, PassageIndex, tokens

SEED = 42


def squad_sample(path=SQUAD, seed=SEED, n_train=1000, n_val=200):
    """Split by article, then sample one QA per distinct paragraph."""
    rng = random.Random(seed)
    # One random QA per paragraph. Never split passages from the same article.
    df = pd.read_parquet(path, columns=["title", "question", "context", "answers"])
    df = df.rename(columns={"title": "book", "context": "text"})
    df = df[df.text.str.split().str.len().between(55, 145)].copy()
    df = df[df.question.map(lambda q: len(tokens(q)) >= 3)]
    df = df.sample(frac=1, random_state=seed).drop_duplicates("text").drop_duplicates("question")
    df["answer"] = df.answers.map(lambda a: a["text"][0])
    df = df[["book", "question", "text", "answer"]]
    titles = sorted(df.book.unique())
    rng.shuffle(titles)
    mask = df.book.isin(titles[:int(.8 * len(titles))])
    train = df[mask].sample(n_train, random_state=seed).reset_index(drop=True)
    valid = df[~mask].sample(n_val, random_state=seed).reset_index(drop=True)
    for key in ["book", "text", "question"]:
        if not set(train[key]).isdisjoint(valid[key]):
            raise ValueError(f"Split leakage in {key}")
    return train, valid


def build_pairs(frame, encoder, seed=SEED):
    """A positive, three random negatives and two hard negatives per query.

    Reuse these six slots to build two balanced-by-design comparisons with
    one positive and three negatives each. Validation always uses hard negatives.
    """
    rng = np.random.default_rng(seed)
    docs = frame.reset_index(drop=True).copy()
    docs["page"] = np.arange(len(docs)) + 1
    index = PassageIndex(docs, encoder)
    vectors = encoder.encode(docs.question)
    samples = []
    lowered = [s.casefold() for s in index.texts]
    for i, r in enumerate(docs.itertuples(index=False)):
        scores = index.scores(r.question, vectors[i])
        # Remove the true source and passages with the labelled answer string.
        answer = r.answer.casefold().strip()
        exact = re.compile(r"(?<!\w)" + re.escape(answer) + r"(?!\w)")
        allowed = [j for j in np.argsort(-scores["Hybrid"], kind="stable")
                   if j != i and (answer not in lowered[j] or not exact.search(lowered[j]))]
        if len(allowed) < 5:
            raise ValueError("Too few alternative passages for negative sampling")
        hard = allowed[:2]
        random_ids = rng.choice(allowed[2:], 3, replace=False)
        samples.append(index.features(r.question, scores, [i, *random_ids, *hard]))
    return np.stack(samples)


def pair_split(samples, hard=True):
    slots = [0, 1, 4, 5] if hard else [0, 1, 2, 3]
    x = samples[:, slots, :].reshape(-1, len(FEATURES))
    y = np.tile([1, 0, 0, 0], len(samples)).astype(np.float32)
    return x, y


class Ranker(nn.Module):
    """Eight standardized signals go into a small feed-forward neural network."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(len(FEATURES)))
        self.register_buffer("scale", torch.ones(len(FEATURES)))
        self.layers = nn.Sequential(nn.Linear(len(FEATURES), 128), nn.ReLU(),
                                    nn.Dropout(.2), nn.Linear(128, 64), nn.ReLU(),
                                    nn.Linear(64, 1))

    def forward(self, x):
        return self.layers((x - self.mean) / self.scale).squeeze(-1)

    def predict(self, x):
        self.eval()
        with torch.inference_mode():
            return self(torch.as_tensor(x, dtype=torch.float32)).sigmoid().numpy()

    def save(self, path):
        torch.save(dict(features=FEATURES, encoder=REVISION, state=self.state_dict()), path)

    @classmethod
    def restore(cls, path):
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if obj["features"] != FEATURES or obj["encoder"] != REVISION:
            raise ValueError("Checkpoint and search features are incompatible")
        model = cls()
        model.load_state_dict(obj["state"])
        return model.eval()


def train_ranker(train_set, valid_set, epochs=18, seed=SEED):
    """Keep the epoch with the lowest held-out binary cross-entropy."""
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    x, y = map(torch.from_numpy, train_set)
    xv, yv = map(torch.from_numpy, valid_set)
    model = Ranker()
    model.mean.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp(min=1e-5))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    loss = nn.BCEWithLogitsLoss()
    trace = []
    best = np.inf
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(x)).split(64):
            optimizer.zero_grad()
            batch_loss = loss(model(x[ids]), y[ids])
            batch_loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_loss = loss(model(x), y).item()
            val_loss = loss(model(xv), yv).item()
            val_accuracy = ((model(xv) >= 0) == yv.bool()).float().mean().item()
        trace.append((epoch, train_loss, val_loss, val_accuracy))
        if val_loss < best:
            best = val_loss
            state = copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model.eval(), pd.DataFrame(trace, columns=["epoch", "train", "validation", "val_accuracy"])


def fit_both(train_pairs, validation_pairs):
    val = pair_split(validation_pairs, hard=True)
    rankers, histories, reports = {}, {}, []
    for label, hard in [("ANN random", False), ("ANN mixed", True)]:
        model, curve = train_ranker(pair_split(train_pairs, hard), val)
        rankers[label], histories[label] = model, curve
        predictions = model.predict(val[0]) >= .5
        reports.append((label, int(curve.validation.idxmin()) + 1,
                        curve.validation.min(), (predictions == val[1]).mean(),
                        f1_score(val[1], predictions, zero_division=0)))
    report = pd.DataFrame(reports, columns=["model", "epoch", "loss", "accuracy", "F1"])
    return rankers, histories, report
