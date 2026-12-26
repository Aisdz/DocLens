"""Build the self-contained Pages demo from the actual index and saved models."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from documents import read_pdf, make_windows, read_benchmark
from resources import book_paths, prepare
from retrieval import MiniLM, PassageIndex
from ranking import Ranker


def excerpt(text):
    words = text.split()
    # Prefer an intact sentence start over the preceding window's tail.
    start = next((i for i in range(1, min(14,len(words)-16))
                  if words[i-1].endswith(('.', '?','!')) and words[i][:1].isupper()), 0)
    return ' '.join(words[start:start+24])


def build():
    prepare()
    books = {p.stem:read_pdf(p) for p in book_paths()}
    questions = read_benchmark('data/questions.psv',books)
    encoder = MiniLM()
    index = PassageIndex(make_windows(books),encoder)
    rankers = {f'ANN {name}':Ranker.restore(ROOT/f'models/{name}.pt')
               for name in ('random','mixed')}
    counts = index.vectorizer.transform(index.texts).tocsc()
    posting = {}
    # Alternating window ID and term frequency, in the same order as the notebook.
    for word, j in index.vectorizer.vocabulary_.items():
        a,b = counts.indptr[j:j+2]
        posting[word] = np.column_stack((counts.indices[a:b], counts.data[a:b])).astype(int).ravel().tolist()
    cases=[]
    saved = pd.read_csv('results/rankings.csv').set_index(['question','method'])
    for q, vec in zip(questions.itertuples(), encoder.encode(questions.question)):
        examples={'all':{}}
        ranks=index.rank(q.question,rankers,query_vec=vec)
        for name,(ids,scores) in ranks.items():
            actual = [index.keys[i] for i in ids]
            pos = actual.index((q.book,q.page))+1 if (q.book,q.page) in actual else 0
            expected = saved.loc[(q.question,name)]
            assert pos == expected['rank'] and actual[0]==(expected.first_book,expected.first_page), (q.question,name)
            examples['all'][name] = [pos,[[int(i),round(float(s),6)] for i,s in zip(ids[:3],scores[:3])]]
        cases.append(dict(topic=q.topic,style=q.style,q=q.question,book=q.book,page=q.page,results=examples))
    docrows = [[list(books).index(r.book),r.page,excerpt(r.text)] for r in index.frame.itertuples()]
    data = dict(books=list(books),docs=docrows,stop=sorted(ENGLISH_STOP_WORDS),terms=posting,cases=cases)
    source=ROOT/'interface'
    page=(source/'page.html').read_text()
    payload=json.dumps(data,separators=(',',':'),ensure_ascii=False).replace('<',r'\u003c')
    out=page.replace('/* STYLES */',(source/'style.css').read_text()).replace('/* SEARCH */',(source/'search.js').read_text()).replace('/* APP */',(source/'app.js').read_text()).replace('DATA_JSON',payload)
    (ROOT/'docs/index.html').write_text(out, encoding='utf8')
    print(len(docrows),'passages,',len(cases),'questions,',len(out.encode()),'bytes')

if __name__=='__main__':
    build()
