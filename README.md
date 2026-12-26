# DocLens
## [🌐 Try DocLens — Live Demo](https://aisdz.github.io/DocLens/)

Test the search engine directly in your browser.
No installation or additional setup required.

[Read the executed research notebook](DocLens.ipynb) · [Offline reading copy](results/DocLens.html) · [Review the question set](data/questions.psv) · [Inspect 756 rankings](results/rankings.csv)

Can a model trained on Wikipedia find a page in an unfamiliar textbook? DocLens searches PDFs on the CPU and returns the passage, book name and physical PDF page. The notebook contains the implementation, output tables, model comparisons, four static figures, errors, limitations and citations. Reading the saved notebook requires no setup.

## Interactive Demo

The [live application](https://aisdz.github.io/DocLens/) provides two modes:

- **Search books** — Enter a custom question, select a textbook and
  switch between BM25 and TF-IDF to retrieve the three most relevant
  pages with excerpts and relevance scores.
- **Compare models** — Explore the experimental results of all six
  retrieval methods across 126 benchmark questions. Change the topic
  and question wording to investigate differences in model performance.

Keyword retrieval runs directly in the browser. Neural model
comparisons use precomputed results from the research notebook.

### Application Screenshots

**Textbook Search**

![Textbook Search](results/screenshots/search.png)

**Model Comparison**

![Model Comparison](results/screenshots/compare.png)

The application source code is available in the [interface](interface/)
directory.

## Experimental Results

![Reference-page hits in the top three results for each method](results/hit3.png)

## Findings

Across 126 questions, the random-negative neural ranker found the designated page in the first three results 80 times. Hybrid search returned that page first most often, on 54 questions. The ranker with the strongest Wikipedia validation F1 did not lead on textbook retrieval.

| Method | First result | Top three | MRR@20 |
|---|---:|---:|---:|
| TF-IDF | 38 | 63 | 0.425 |
| BM25 | 47 | 72 | 0.482 |
| MiniLM | 45 | 67 | 0.477 |
| Hybrid | 54 | 73 | 0.537 |
| ANN random | 52 | 80 | 0.535 |
| ANN mixed | 50 | 72 | 0.510 |

The first two result columns count questions. MRR@20 is mean reciprocal rank with zero credit beyond 20. We marked one page per topic. Alternate correct pages can count as misses. A topic-level bootstrap puts the top-three gain of ANN random over hybrid at about 0 to 11.9 percentage points. This small study cannot establish superiority on new domains.

## Run on macOS

Open **Open_DocLens.command** in Finder, or use the Terminal commands below from the repository folder. The launcher prepares a local environment and opens JupyterLab. An internet connection is needed for first-time setup. It does not publish anything.

```bash
bash Setup.command
bash Open_DocLens.command
```

In JupyterLab, choose the Python 3 kernel, restart it, run all cells in order and save the notebook with outputs. The first run encodes 16,621 passages. A second run uses the local cache. The environment supports CPU inference without an API key. Allow several minutes on the first run.

### Other platforms or manual setup

The experiments were conducted using Python 3.12.1 and PyTorch
2.11.0 on CPU. Python 3.12 is recommended for compatibility with
the pinned dependencies. No dedicated GPU, paid API or external
inference service is required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python resources.py
python -m jupyterlab DocLens.ipynb
```

### Input data

The repository excludes entire books, large pretrained weights and caches. The notebook checks for the PDF files in `books/` or `../books/` and tries the official links only for missing files. Download links may change as new editions are released. The checksums in [resources.py](resources.py) and short anchors in the benchmark help detect edition changes. If a publisher has moved to a newer edition, provide the listed version before interpreting page-level scores.

| Local name | Source | Reference PDF |
|---|---|---|
| deep_learning.pdf | [Dive into Deep Learning](https://d2l.ai/) | Second edition, PyTorch, 2026.12.02, 3,251 pages |
| psychology.pdf | [Introduction to Psychology](https://opentextbc.ca/introductiontopsychology/) | First Canadian edition, 786 pages |
| python.pdf | [Think Python](https://greenteapress.com/wp/think-python-2e/) | Second edition, version 2.4.1, 244 pages |

The [SQuAD 1.1 training split](https://huggingface.co/datasets/rajpurkar/squad) supplies 1,000 training and 200 validation questions from disjoint article groups. Each question yields one positive and three negatives per model. Two 9,473-parameter PyTorch networks learn relevance from eight numerical features. [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) stays frozen.

The separate textbook benchmark contains 42 topics with direct, paraphrased and scenario questions. The models are trained without these labels. Each ranking CSV row includes the first prediction, the designated source and the rank within the first 20 results. A rank of 0 means the reference page fell outside the top 20.

## Search your own book without retraining

Run this from the project root after setup. Both small neural checkpoints are included. Choose `models/mixed.pt` to reproduce the notebook demonstration or `models/random.pt` for the other experiment.

```python
from ranking import Ranker
from retrieval import DocLens, MiniLM

lens = DocLens(MiniLM(), Ranker.restore("models/mixed.pt"))
lens.load("../books/python.pdf")
print(lens.search("What does an accumulator do?"))
lens.load("../books/psychology.pdf")   # Replaces the book and keeps both models
print(lens.search("Why does spacing out practice help?"))
lens.load("../books/python.pdf", replace=False)
print(lens.search("What is memory?", book="python"))
```

Replace the example path with any text-based PDF or directory. Page numbers refer to the PDF viewer. Images are not transcribed. The system retrieves passages and can return weak matches for unanswerable questions.

## Reproducibility and Verification

The executed notebook includes all experimental outputs, tables,
visualizations and prediction examples. The results can be reviewed
directly on GitHub without executing the notebook.

An [offline HTML report](results/DocLens.html) is also available
for download.

The following commands verify the implementation and saved outputs:

```bash
python -m unittest discover -s tests -v
python tools/check_outputs.py
```

The project includes the trained neural model checkpoints, benchmark
questions and experimental rankings. Small numerical differences
may occur across different hardware and library versions.

### Repository Structure

| Directory / File | Description |
|---|---|
| `DocLens.ipynb` | Complete research notebook with executed outputs |
| `data/` | Textbook evaluation benchmark |
| `models/` | Trained neural ranking models |
| `results/` | Experimental results, figures and screenshots |
| `interface/` | Web application source code |
| `docs/` | Published web application |
| `tests/` | Automated tests |
| `tools/` | Notebook generation and verification utilities |
| `documents.py` | PDF extraction and preprocessing |
| `retrieval.py` | Retrieval algorithms and document indexing |
| `ranking.py` | Neural ranking architecture and training |
| `resources.py` | Dataset and model resource management |
| `requirements.txt` | Python dependencies |

## Attribution

The SQuAD dataset by Rajpurkar and colleagues is CC BY-SA 4.0. The MiniLM model and BERT uncased vocabulary use Apache 2.0. Book excerpts were extracted and normalized for educational use. The deep learning text by Zhang, Lipton, Li and Smola is CC BY-SA 4.0. Think Python by Allen Downey is CC BY-NC 3.0. Introduction to Psychology by Stangor and Walinga is CC BY-NC-SA 4.0 except where noted. See the notebook for original sources, model and algorithm references, and method details.

### AI Assistance

ChatGPT/Codex assisted with project design, debugging, question drafting, figures and interpretation. All reported rankings are measured outputs. The benchmark is AI-assisted.

All reported metrics, predictions and visualizations were obtained
from actual project executions. The evaluation benchmark was
prepared with AI assistance, which is acknowledged as a limitation
of the study.
