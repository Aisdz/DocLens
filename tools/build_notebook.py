"""Rebuild the unexecuted notebook with the tested implementation inlined."""
from pathlib import Path
import re
import textwrap
import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(text):
    cells.append(nb.v4.new_markdown_cell(textwrap.dedent(text).strip()))


def code(text):
    text = textwrap.dedent(text).strip()
    compile(text, "<notebook>", "exec")
    cells.append(nb.v4.new_code_cell(text))


def section(filename, start=None, end=None):
    src = (ROOT / filename).read_text()
    a = src.index(start) if start else 0
    b = src.index(end, a) if end else len(src)
    block = re.sub(r"^from (?:resources|documents|retrieval|ranking) import .*\n", "", src[a:b], flags=re.M)
    code(block)


md("""
# DocLens
## Can a search model trained on Wikipedia find the right textbook page?

A student remembers that some neurons are turned off during training but forgets the word **dropout**. Searching the index by name is easy. Finding the explanation from a description is harder.

DocLens takes a question and returns ranked passages with book names and PDF page numbers. It can search one book, compare several books or replace the entire collection without retraining. The excerpts are source text, so a reader can check what the system actually found.

> **Main finding** · Across 126 questions, the neural ranker trained on random alternatives placed the designated page in the top three 80 times (63.5%). Hybrid search had the most correct first choices, 54 (42.9%). The seven-question gain in top-three hits over hybrid search is uncertain when we resample topics.

**Research questions**

1. Which search method puts the reference page in the first three results most often?
2. Does the answer change when a question is paraphrased or asked as a practical problem?
3. Does a neural ranker trained on difficult examples transfer from Wikipedia to textbooks?
4. How much do passage length and restricting the book affect the result?

**Prediction before scoring.** Exact terms should help lexical search. Meaning-based retrieval should help when vocabulary changes. Closely related incorrect examples may help the ranker learn finer distinctions.

**Reading guide.** Section 1 shows a real search. Sections 2–5 explain the data and training. Section 6 compares the methods. Sections 7–9 examine errors, document switching and conclusions. All plots and tables are computed here.

To reproduce, open this notebook at the repository root after installing the requirements. Run all cells in order on CPU. The first run needs the three PDF editions, the public SQuAD split and MiniLM. Subsequent runs reuse cached text and embeddings. No API key is needed.
""")
md("""
## 1 · What a student sees

This short example uses a keyword search before any neural training. The number in each citation is the **physical PDF page**, starting at one. It may differ from the number printed inside the book.
""")
code("""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import sys, time, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from IPython.display import display, Markdown
import textwrap
from sklearn.metrics import confusion_matrix


pd.set_option("display.max_colwidth", 88)
ink, teal, blue, gold = "#172C42", "#057568", "#3875B8", "#BE562F"
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "text.color": ink,
                     "axes.labelcolor": ink, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#B3C1CD", "axes.titlepad": 12,
                     "xtick.color": ink, "ytick.color": ink})
def show(fig):
    fig.tight_layout(pad=1.4)
    display(fig)
    plt.close(fig)

print("Python", sys.version.split()[0], " | PyTorch", torch.__version__, " | CPU")
""")
md("""
### Public inputs and file checks

A file hash checks whether the edition has changed. An edition change matters because a new preface could shift all the page labels. Nothing in this step uploads books or student questions.
""")
section("resources.py",end='if __name__ == "__main__"')
section("documents.py",end="def read_benchmark")
code("""
pdfs = book_paths()
books = {p.stem: read_pdf(p) for p in pdfs}
titles = {"deep_learning": "Deep learning", "psychology": "Psychology", "python": "Python"}
windows = make_windows(books)
example = "What does the modulus operator return?"
from sklearn.feature_extraction.text import TfidfVectorizer

# A quick, scoped preview. The controlled comparison below uses the complete index.
preview = windows[windows.book == "python"].reset_index(drop=True)
finder = TfidfVectorizer(stop_words="english", sublinear_tf=True)
preview_matrix = finder.fit_transform(preview.text)
scores = (preview_matrix @ finder.transform([example]).T).toarray().ravel()
top = preview.iloc[scores.argmax()]
print(example)
print(f"Think Python  ·  PDF page {top.page}  ·  TF-IDF cosine {scores.max():.3f}")
print(textwrap.fill(top.text[:385], width=88))
""")
md("""
## 2 · Books, questions and ground truth

| Source | Edition used | What makes retrieval difficult |
|---|---|---|
| [Dive into Deep Learning](https://d2l.ai/) | Second edition, PyTorch, 2026.12.02 | Technical vocabulary, formulas and code |
| [Think Python](https://greenteapress.com/wp/think-python-2e/) | Second edition, version 2.4.1 | Short operators and similar programming concepts |
| [Introduction to Psychology](https://opentextbc.ca/introductiontopsychology/) | First Canadian edition | Long explanations and people describing the same experience in different ways |

PDFium reads the text layer. Cleaning repairs broken lines and removes recurring page furniture. A page becomes one or more windows of up to **128 whitespace-separated words**, with 24 words of overlap to preserve context. Fragments shorter than 20 words are skipped. We never join separate pages. Tables, figures and mathematical notation can still lose meaning.

A passage index uses the contents of all three books. Their question labels never enter the neural training loop. SQuAD provides a separate source of supervision.
""")
code("""
inventory = pd.DataFrame([
    (titles[name], len(pages), sum(len(s.split()) for s in pages),
     windows.loc[windows.book == name, "page"].nunique(), (windows.book == name).sum())
    for name, pages in books.items()
], columns=["Book", "PDF pages", "Raw words", "Indexed pages", "Passages"])
display(inventory)
print(f"{inventory['PDF pages'].sum():,} PDF pages → {len(windows):,} passages")
raw = books["deep_learning"][66]
print("Raw extraction", repr(raw[:75]))
print("Cleaned text", clean_page(raw)[:75])
fig, ax = plt.subplots(figsize=(8.2, 2.55))
bars = ax.barh(inventory.Book, inventory.Passages, color=[teal, blue, gold], height=.52)
ax.bar_label(bars, labels=[f"{v:,}" for v in inventory.Passages], padding=6)
ax.invert_yaxis()
ax.set_xlim(0, inventory.Passages.max()*1.14)
ax.set_title("Most candidate passages come from one book", loc="left")
ax.set_xlabel("Number of searchable passages")
show(fig)
""")
md("""
### How relevance was defined

The project benchmark contains 14 topics per book. Each has three English questions and one designated evidence page. The **direct** version names a concept, a **paraphrase** describes it in other words, and a **scenario** puts it in context. The three variants are related, so later uncertainty estimates resample topics.

The questions were drafted with AI assistance from book passages and fixed before running retrieval. Each short anchor checks that the expected text exists at the labelled page. A match confirms the location only. Other pages may also give a good answer. The question file contains no model scores, and only the question string is sent to the main search.
""")
section("documents.py","def read_benchmark")
code("""
questions = read_benchmark("data/questions.psv", books)
assert len(questions) == 126 and questions.topic.nunique() == 42
assert set(zip(questions.book, questions.page)) <= set(zip(windows.book, windows.page))
display(pd.crosstab(questions.book.map(titles), questions["style"], margins=True))
for r in questions[questions.topic == "Dropout"].itertuples():
    print(textwrap.fill(r.style.title() + "  ·  " + r.question, width=88))
print("Reference  ·  Deep learning, PDF page 316")
""")
md("""
## 3 · Three ways of finding a passage

**TF-IDF** rewards distinctive words shared by the question and passage. A logarithm dampens repeated terms. Cosine similarity compares their normalized vectors.

**BM25** also matches terms. It limits the benefit of repetition and adjusts for passage length. We fix saturation at 1.5 and length normalization at 0.75. Both lexical methods use the same lowercased word tokens and English stop list. This can lose operators such as %.

**MiniLM** is a frozen six-layer Transformer. It reads up to 256 WordPiece tokens per input. We average the unpadded token representations, normalize the resulting 384 values and use a dot product for cosine similarity. Long code or formula windows may be truncated. Only the small ranker in Section 5 learns new weights.
""")
section("retrieval.py",end="def reciprocal_fusion")
code("""
prepare()
encoder = MiniLM()
print("Encoder", MINILM_ID)
print("Frozen parameters", f"{sum(p.numel() for p in encoder.model.parameters()):,}")
print("Parameters updated inside MiniLM", sum(p.numel() for p in encoder.model.parameters() if p.requires_grad))
print("Example tokens", encoder.tokenizer.tokenize("How does backpropagation work?"))
""")
md("""
### Hybrid search and page ranking

Reciprocal rank fusion adds **1 / (30 + rank)** from BM25 and MiniLM for every positive score. A passage ranked highly by both receives two strong votes. This avoids comparing raw BM25 scores with cosine scores directly.

The best-scoring window represents each page. Neural models may reorder the first 20 hybrid pages but cannot introduce a page outside that set. The feature vector combines two cosine similarities, BM25 per query term, word and bigram overlap, two measures of rare-word coverage and a cosine–overlap interaction. No position, filename or reference answer is included.
""")
section("retrieval.py","def reciprocal_fusion","class PassageIndex")
section("retrieval.py","class PassageIndex","class DocLens")
md("""
## 4 · Training pairs from a different source

[SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) contains questions written about Wikipedia paragraphs. One label identifies the source passage for each question. We turn this reading task into a passage ranking task.

We use the public **training split** only. We keep paragraphs of 55–145 words, require three content tokens in a question, remove repeated questions and keep one question per paragraph. The split is by article title before sampling. The external validation set chooses the checkpoint. The books form the final retrieval benchmark.

Each training question has one source and three alternatives. The random condition uses three randomly sampled alternatives outside the two hardest candidates. The mixed condition uses one random alternative and the two highest-ranked competing passages. Candidates with the annotated answer as a whole phrase are excluded to reduce false negatives. The remaining labels can still be noisy.
""")
section("ranking.py",end="class Ranker")
code("""
train, valid = squad_sample()
display(pd.DataFrame({
    "Split": ["Training", "Validation"],
    "Articles": [train.book.nunique(), valid.book.nunique()],
    "Questions": [len(train), len(valid)],
    "Pairs per model": [4*len(train), 4*len(valid)]
}))
print("Shared articles", len(set(train.book) & set(valid.book)))
print("Example training question", train.question.iloc[0])
train_pairs = build_pairs(train, encoder)
valid_pairs = build_pairs(valid, encoder, SEED+1)
feature_example = pd.DataFrame(train_pairs[0, [0,1,4]].T,
                               index=FEATURES, columns=["Source", "Random alternative", "Hard alternative"])
display(feature_example.round(3))
""")
md("""
## 5 · Learning to rank on CPU

The multilayer perceptron maps eight standardized signals to 128 hidden units, then 64, then a single logit. ReLU adds nonlinearity. Dropout removes 20% of the first hidden layer during training. Sigmoid converts a logit into a ranking score. The score is not a calibrated probability of answering the question.

Both runs use seed 42, AdamW, a learning rate of 0.001, weight decay 0.01, batches of 64 and 18 epochs. Feature scaling uses the training pairs only. We restore the epoch with the lowest validation binary cross-entropy. Both models see the same mixed validation set.
""")
section("ranking.py","class Ranker","def train_ranker")
section("ranking.py","def train_ranker")
code("""
rankers, histories, validation = fit_both(train_pairs, valid_pairs)
print("Trainable parameters per ranker", sum(p.numel() for p in rankers["ANN mixed"].parameters()))
display(validation.round(4))
rankers["ANN mixed"].save(CACHE / "ranker.pt")
rankers["ANN random"].save(CACHE / "random.pt")
saved = Ranker.restore(CACHE / "ranker.pt")
xv, yv = pair_split(valid_pairs)
np.testing.assert_allclose(saved.predict(xv), rankers["ANN mixed"].predict(xv))
print("Checkpoint restored. All validation scores agree.")
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
for ax, (name, curve) in zip(axes[:2], histories.items()):
    ax.plot(curve.epoch, curve.train, color=blue, label="Training")
    ax.plot(curve.epoch, curve.validation, color=gold, label="Validation")
    best = curve.loc[curve.validation.idxmin()]
    ax.scatter(best.epoch, best.validation, s=45, color=ink, zorder=3)
    ax.set(title=name, xlabel="Epoch", ylabel="Binary cross-entropy", ylim=(0,None))
    ax.legend(frameon=False, fontsize=8)
    ax.set_xticks([1,6,12,18])
cm = confusion_matrix(yv, saved.predict(xv) >= .5)
ax = axes[2]
ax.imshow(cm, cmap="Blues")
ax.set(title="Mixed model · validation", xlabel="Predicted", ylabel="Actual")
ax.set_xticks([0,1], ["Other","Source"])
ax.set_yticks([0,1], ["Other","Source"])
for (i,j), count in np.ndenumerate(cm):
    ax.text(j,i,str(count),ha="center",va="center",size=13,
            color="white" if count > cm.max()/2 else ink)
show(fig)
print("F1 at a fixed 0.5 cutoff on the same validation pairs")
for row in validation.itertuples():
    print(f"{row.model}  {row.F1:.3f}   ·   selected epoch {row.epoch}")
""")
md("""
The dot marks the checkpoint with the lowest validation loss. A model can separate unrelated passages well while struggling with similar ones. In the next experiment we change both the documents and the task. Pair classification F1 on Wikipedia cannot tell us how often a textbook page ranks in the top three.
""")
md("""
## 6 · How often is the right page near the top?

The primary measure is **Hit@3**. Each question earns one point if its reference page occurs among the first three distinct results. Hit@1, Hit@5 and Hit@20 use the same rule. **MRR@20** averages the reciprocal of the first correct rank, assigning zero when the reference is outside the first 20. For example, a result at rank four earns 0.25.

Every method sees the same questions. All three books are searchable at once. A correct page number in the wrong book receives no credit.
""")
section("retrieval.py", "def evaluate")
code("""
start = time.perf_counter()
index = PassageIndex(windows, encoder)
print("Embedding matrix", index.embeddings.shape)
print(f"Index load or build took {time.perf_counter()-start:.1f} s. Cached blocks are reused.")
results = evaluate(index, questions, rankers)
scores = summary(results)
display(scores.round(3))
results.to_csv(CACHE / "rankings.csv", index=False)
assert (results.groupby("method").size() == len(questions)).all()
assert scores.loc["ANN mixed", "Hit@20"] == scores.loc["Hybrid", "Hit@20"]
""")
code("""
counts = results.groupby("method",sort=False)["Hit@3"].sum()
fig, ax = plt.subplots(figsize=(9, 3.6))
colors = [teal if n == counts.max() else "#91ABBF" for n in counts]
bars = ax.barh(counts.index, counts, height=.62, color=colors)
ax.bar_label(bars, labels=[f" {n}   ({n/len(questions):.1%})" for n in counts], padding=4, fontsize=10)
ax.set(xlim=(0,len(questions)*1.12), xlabel="Questions with a reference page in the first three results")
ax.set_title(f"All books together  /  {len(questions)} questions", loc="left")
ax.invert_yaxis()
ax.set_axisbelow(True)
ax.xaxis.grid(color="#E6ECF0")
show(fig)
best_name = counts.idxmax()
print(f"Highest Hit@3   {best_name}   {counts.max()} of {len(questions)}")
print(f"Hybrid candidate ceiling   {scores.loc['Hybrid', 'Hit@20']:.1%} of questions")
""")
md("""
### Does the method depend on the wording or subject?

Each panel shows the percentage of reference pages found in the top three. The colour scale is the same for both panels. Each column contains 42 questions.
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(10, 4.25))
for ax, column, keys, labels in [
    (axes[0], "style", ["direct","paraphrase","scenario"], ["Direct","Paraphrase","Scenario"]),
    (axes[1], "book", list(titles), ["Deep learning","Psychology","Python"])]:
    data = results.pivot_table(index="method",columns=column,values="Hit@3").loc[scores.index,keys]
    ax.imshow(data, vmin=0, vmax=1, cmap="GnBu", aspect="auto")
    ax.set_xticks(range(3), labels, fontsize=9)
    ax.set_yticks(range(len(data)),data.index)
    ax.set_title("By question type" if column == "style" else "By book",loc="left")
    for (i,j), v in np.ndenumerate(data.to_numpy()):
        ax.text(j,i,f"{v:.0%}",ha="center",va="center",
                color="white" if v > .68 else ink,weight="bold")
show(fig)
for kind, group in results.groupby("style"):
    s = group.groupby("method")["Hit@3"].mean()
    print(f"{kind:11}  BM25 {s['BM25']:.1%}    MiniLM {s['MiniLM']:.1%}    ANN mixed {s['ANN mixed']:.1%}")
""")
md("""
### How much confidence should we put in a difference?

The point estimate is the difference in Hit@3 on the same questions. We sample 42 topics with replacement 2,000 times, keeping all three variants of a topic together. A range crossing zero means the direction is uncertain for this small benchmark. These intervals describe variability across sampled topics, not across all books or training seeds.
""")
code("""
topic_scores = results.pivot_table(index="topic", columns="method", values="Hit@3")
draws = np.random.default_rng(42).integers(len(topic_scores), size=(2000,len(topic_scores)))
comparisons = []
for left, right in [("MiniLM", "BM25"), ("Hybrid", "MiniLM"),
                    ("ANN random", "Hybrid"), ("ANN mixed", "Hybrid"), ("ANN mixed", "ANN random")]:
    diff = (topic_scores[left] - topic_scores[right]).to_numpy()*100
    low, high = np.quantile(diff[draws].mean(1), [.025,.975])
    comparisons.append((left+" minus "+right, diff.mean(), low, high))
intervals = pd.DataFrame(comparisons,columns=["Comparison", "Change (pp)", "2.5%", "97.5%"])
display(intervals.round(1).replace(-0.0, 0.0))
""")
md("""
The gain from the random-negative ranker over hybrid search is about 5.6 percentage points. Its lower interval endpoint rounds to zero. We cannot confidently predict a gain on another set of topics. On the direct questions this ranker finds 38 of 42 reference pages in the first three. With paraphrases it finds 19. The original prediction that MiniLM would beat keyword search on paraphrases also fails here. MiniLM trails BM25 by two hits in that group.

## 7 · Where does the system fail?

A missing reference can have two different causes. The correct page may never enter the hybrid shortlist, or a ranker can move a good candidate below third place. There is also a measurement issue if another page answers the question.
""")
code("""
wide = results.pivot(index=["topic","style"],columns="method",values="rank")
entered = wide.Hybrid > 0
before = wide.Hybrid.between(1,3)
after = wide["ANN mixed"].between(1,3)
print(f"Outside the hybrid shortlist              {(~entered).sum():3d}")
print(f"Inside shortlist, still below top three    {(entered & ~before & ~after).sum():3d}")
print(f"Promoted into the first three              {(~before & after).sum():3d}")
print(f"Moved out of the first three               {(before & ~after).sum():3d}")
print(f"Kept in the first three                    {(before & after).sum():3d}")
assert not (after & ~entered).any()

examples = results[results.method == "ANN mixed"].copy()
examples["hybrid_rank"] = wide.Hybrid.reindex(pd.MultiIndex.from_frame(examples[["topic","style"]])).to_numpy()
def trace_example(label, selection):
    if selection.empty:
        print(label, "· no example in this run")
        return
    r = selection.iloc[0]
    print("\\n"+textwrap.fill(label+"  ·  "+r.question, width=88))
    print(f"Reference    {titles[r.book]} p. {r.page}   |   First result    {titles[r.first_book]} p. {r.first_page}")
    print(f"Reference rank   Hybrid {r.hybrid_rank or '>20'}   →   ANN mixed {r['rank'] or '>20'}")

trace_example("Recovered", examples[(examples.hybrid_rank > 3) & examples["rank"].between(1,3)])
trace_example("Demoted", examples[examples.hybrid_rank.between(1,3) & (examples["rank"] > 3)])
trace_example("Retrieval miss", examples[examples.hybrid_rank == 0])
""")
md("""
### Testing two simpler changes

We shorten windows from 128 to 80 words and hold the overlap at 24 words. This experiment uses only the lexical methods, so no new neural embeddings are needed. We also run the original methods with an ideal book filter. That experiment uses the known source book to simulate a student who already selected it. It is deliberately separate from the main unrestricted test.
""")
code("""
short_index = PassageIndex(make_windows(books, 80, 24))
short_results = evaluate(short_index, questions)
length_table = pd.concat([summary(short_results)["Hit@3"].rename("80 words"),
                          scores.loc[["TF-IDF","BM25"],"Hit@3"].rename("128 words")],axis=1)
display(length_table.round(3))
del short_index
restricted = evaluate(index, questions, rankers, within_book=True)
scope_table = pd.concat([scores["Hit@3"].rename("All books"),
                         summary(restricted)["Hit@3"].rename("Book selected")],axis=1)
scope_table["Change (pp)"] = 100*(scope_table["Book selected"]-scope_table["All books"])
display(scope_table.round(3))
""")
md("""
### A closer look at two questions

The dropout example tests the original motivation for this project. The second example asks about holding and manipulating information, a broad description that also appears in unrelated contexts. We compare the reference with the page actually returned.
""")
code("""
for topic in ["Dropout", "Active memory"]:
    case = results[(results.topic == topic) & (results["style"] == "paraphrase")]
    display(Markdown("**" + case.question.iloc[0] + "**"))
    display(case[["method", "page", "first_book", "first_page", "rank"]].rename(
        columns={"page": "reference", "rank": "reference rank"}).replace({"reference rank": {0: ">20"}}))
""")
md("""
On the dropout paraphrase, both keyword methods miss the designated page in their first 20 results. MiniLM retrieves it first. This example shows why semantic retrieval is useful even when it does not lead the overall table.

For working memory, page 74 includes a figure credit about a brain scan. Page 384 explains the mental processes. A mention can be relevant to the subject without answering the question. A follow-up study could separate references and captions from explanatory paragraphs before indexing, then test that change on new questions.
""")
md("""
Shorter windows improve TF-IDF by one question but cost BM25 four. Selecting the correct book changes the main Hit@3 results by at most two questions. Much of the remaining difficulty is distinguishing similar pages inside the same book.

## 8 · Switching books without retraining

The next cell defines the reusable search interface. Choose one book with the optional book argument, or leave it empty to search the whole collection. Loading a different path replaces the index by default. The neural weights stay fixed. A score orders candidates within a method and is not directly comparable across methods.
""")
section("retrieval.py","class DocLens","def evaluate")
code("""
lens = DocLens(encoder, saved)
lens.index, lens.books = index, books

def search_table(question, book=None, method="Neural", top=3):
    hits = lens.search(question, book=book, method=method, top=top)
    display(Markdown("**" + question + "**"))
    display(hits.assign(score=hits.score.round(3), book=hits.book.map(titles),
                        text=hits.text.str.slice(0,105)).rename(columns={"text":"Passage opening"}))

for name, prompt in [("python", "What happens when a recursive call reaches the base case?"),
                     ("psychology", "What does the spacing effect mean for study sessions?"),
                     ("deep_learning", "Why are logits converted into probabilities with softmax?")]:
    search_table(prompt, book=name, top=2)
""")
code("""
shared_query = "What is memory used for?"
switches = []
for name in [None, "psychology", "deep_learning", "python"]:
    hit = lens.search(shared_query, book=name, top=1).iloc[0]
    switches.append((titles.get(name, "All books"), titles[hit.book], hit.page, hit.text[:75]))
print(shared_query)
display(pd.DataFrame(switches, columns=["Search scope","Returned book","PDF page","Passage opening"]))
""")
md("""
To use a new text-based PDF after this run, create a separate index. The original benchmark and its cached documents stay intact.

```python
personal = DocLens(encoder, saved).load("another_book.pdf")
personal.search("What does this author mean by attention?")
personal.load("other_folder", replace=True)
```

The example names are placeholders for your own files. Scanned books without a text layer need OCR first.
""")
code("""
# Time a complete query on the warm index, including fresh question encoding.
# The first call warms up the runtime. Disk I/O for building the index is excluded.
_ = lens.search(shared_query)
times = []
for query in questions.sample(20, random_state=SEED).question:
    t0 = time.perf_counter()
    _ = lens.search(query)
    times.append(1000*(time.perf_counter()-t0))
print(f"20 CPU searches  ·  median {np.median(times):.1f} ms  ·  95th percentile {np.percentile(times,95):.1f} ms")
""")
md("""
## 9 · Conclusion

**A model that wins on Wikipedia validation can lose on textbook search.** The mixed model was much better at classifying individual pairs. The random-negative ranker put the reference in the top three more often on the books. The two tasks reward different behaviour. Pair F1 measures decisions at one threshold, while search depends on ordering closely competing pages. The external passages are also shorter and cleaner than many PDF windows.

**Which method would I use?** The random-negative ranker had the most top-three hits on this benchmark. Hybrid search had the highest first-place hit rate. For a reader who opens a single result, hybrid is an attractive and simpler choice. The notebook keeps the mixed ranker for the live demonstration because its checkpoint was chosen from external validation. Choosing a model based on the final textbook results and reporting it on the same questions would overstate what we know about future books.

**Limits.** Only three English books and 42 topics were tested. Each topic has one designated reference page. Some other pages may be equally valid. The paraphrases are AI-assisted, and hand-designed questions may be easier than real student queries. A different random seed, a second annotator or another edition could change the comparison. All test questions have an intended answer, so this study does not measure how well a system can reject unanswerable questions. The frozen encoder's original pretraining data may overlap public texts.

**Next experiment.** Collect questions written independently by students, have two reviewers mark every useful page and include questions with no supporting passage. Freeze the scoring rule before evaluating another book. Rerun the ranker with several training seeds and report whether the differences persist.
""")
md("""
## Sources and assistance

- Zhang, Lipton, Li and Smola. [Dive into Deep Learning](https://d2l.ai/), second edition. Text licensed under CC BY-SA 4.0. Code has separate terms.
- Downey. [Think Python, second edition](https://greenteapress.com/wp/think-python-2e/). CC BY-NC 3.0.
- Stangor and Walinga. [Introduction to Psychology, first Canadian edition](https://opentextbc.ca/introductiontopsychology/). CC BY-NC-SA 4.0 except where noted.
- Rajpurkar, Zhang, Lopyrev and Liang (2016). [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/), [training data](https://huggingface.co/datasets/rajpurkar/squad). CC BY-SA 4.0. The local pipeline samples questions and creates contrastive pairs.
- [Sentence Transformers, all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Apache 2.0. The model card describes masked mean pooling. [BERT uncased vocabulary](https://huggingface.co/google-bert/bert-base-uncased/blob/main/vocab.txt).
- Robertson and Zaragoza (2009). [The probabilistic relevance framework](https://doi.org/10.1561/1500000019). Cormack, Clarke and Büttcher (2009). [Reciprocal rank fusion](https://doi.org/10.1145/1571941.1572114).
- Implementation uses PDFium via pypdfium2, NumPy, pandas, scikit-learn, Hugging Face Transformers, PyTorch and Matplotlib. No paid endpoint is used.

**AI disclosure.** ChatGPT/Codex assisted with planning, writing and debugging Python, drafting the benchmark questions, running experiments, preparing the figures and interpreting results. The metrics, examples and plots come from the executions shown here. No external result charts were copied.
""")
for i, cell in enumerate(cells):
    cell["id"] = f"doclens-{i:02d}"
book = nb.v4.new_notebook(cells=cells, metadata={
    "kernelspec": dict(display_name="Python 3", language="python", name="python3"),
    "language_info": dict(name="python")})
nb.validate(book)
nb.write(book, ROOT / "DocLens.ipynb")
print("Built",len(cells),"cells")
