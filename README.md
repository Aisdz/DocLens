# DocLens
## [🌐 Try DocLens — Live Demo](https://aisdz.github.io/DocLens/)

Test the search engine directly in your browser.
No installation or additional setup required.

[Read the executed research notebook](DocLens.ipynb) · [Offline reading copy](results/DocLens.html) · [Review the question set](data/questions.psv) · [Inspect 756 rankings](results/rankings.csv)

Can a model trained on Wikipedia find a page in an unfamiliar textbook? DocLens searches PDFs on the CPU and returns the passage, book name and physical PDF page. The notebook contains the implementation, output tables, model comparisons, four static figures, errors, limitations and citations. Reading the saved notebook requires no setup.

## Try the demo

Download [index.html](docs/index.html) using GitHub’s raw file download button and open it in a browser. The file works offline without Python, a GPU or an API key.

- **Search books** accepts any query. Try “How are tuples different from lists?” and select *Think Python*. Switch between BM25 and TF-IDF to see the top three pages, excerpts and scores. The index covers the three project books. To load a different PDF, use the Python example below.
- **Compare models** shows saved results for all six methods on 126 benchmark questions. Choose *Dropout*, change the wording and select a model to see where the reference page ranked. Neural models run in Python and their results are bundled for this comparison.

To publish the demo from this repository, choose **Settings → Pages → Deploy from a branch → main → /docs → Save**. Use the resulting Pages URL as the repository website.

The source is in [interface](interface/). After Python setup, run `python interface/build.py` from the repository root to rebuild the page and check the rankings. With Node.js installed, run `node tests/interface.cjs` to compare live retrieval against Python and exercise the controls. On macOS with Chrome and the project environment installed, double-click **Capture_Demo.command** to save both views under `results/screenshots/`.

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

Use Python 3.12 for the pinned packages. On Linux, a CPU-only PyTorch 2.11.0 wheel may be installed before the remaining requirements. The reference run used the existing Apple Silicon Anaconda environment with Python 3.13.5 and the package versions recorded in the notebook and requirements.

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

## Verification

```bash
python -m unittest discover -s tests -v
python tools/check_outputs.py
```

For an offline reading copy without code, download the HTML file and open it in a browser. Run `python tools/export_report.py` after saving a new notebook to refresh it.

The notebook saves fresh ranks in `.cache/rankings.csv`. The checker compares them with the committed results if both exist. Small changes in ranking are possible with different CPU libraries. Inspect any differences and rerun the notebook before updating reported numbers.

The modules [documents.py](documents.py), [retrieval.py](retrieval.py), [ranking.py](ranking.py) and [resources.py](resources.py) also appear inline in the notebook. [tools/build_notebook.py](tools/build_notebook.py) is for development only. It rebuilds an **unexecuted** notebook and replaces existing outputs.

## Attribution

The SQuAD dataset by Rajpurkar and colleagues is CC BY-SA 4.0. The MiniLM model and BERT uncased vocabulary use Apache 2.0. Book excerpts were extracted and normalized for educational use. The deep learning text by Zhang, Lipton, Li and Smola is CC BY-SA 4.0. Think Python by Allen Downey is CC BY-NC 3.0. Introduction to Psychology by Stangor and Walinga is CC BY-NC-SA 4.0 except where noted. See the notebook for original sources, model and algorithm references, and method details.

ChatGPT/Codex assisted with project design, debugging, question drafting, figures and interpretation. All reported rankings are measured outputs. The benchmark is AI-assisted.
