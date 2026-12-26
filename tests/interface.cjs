const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const html=fs.readFileSync('docs/index.html','utf8');
const payload=html.split('id="corpus">')[1].split('</script>')[0];
const data=JSON.parse(payload), engine=require('../interface/search.js')(data);
assert.equal(data.cases.length,126);
assert.equal(data.docs.length,16621);
for(const c of data.cases){
  assert.equal(Object.keys(c.results.all).length,6);
  for(const method of ['BM25','TF-IDF']){
    const rows=engine.search(c.q,method);
    const [rank,top]=c.results.all[method];
    assert.deepEqual(rows.slice(0,3).map(r=>r[0]),top.map(r=>r[0]),c.q);
    assert.equal(rows.findIndex(([i])=>data.books[data.docs[i][0]]===c.book&&data.docs[i][1]===c.page)+1,rank,c.q);
  }
}
for(const book of data.books){
  const hits=engine.search('learning memory python','BM25',book);
  assert(hits.length>0 && hits.every(([i])=>data.books[data.docs[i][0]]===book));
}
for(const q of ['','the and','zzxqzzxq'])assert.equal(engine.search(q,'BM25').length,0);
console.log('All 252 live top-three lists and reference ranks match Python. Filters and empty results passed.');

// Exercise the bundled handlers with a minimal DOM, without browser dependencies.
class NodeStub{
  constructor(){this.children=[];this.classList={toggle(){}}}
  append(...items){this.children.push(...items)}
  replaceChildren(...items){this.children=items;if(items[0]?.value)this.value=items[0].value}
  setAttribute(){}
  focus(){}
}
const dom=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(m=>[m[1],new NodeStub()]));
dom.corpus.textContent=payload;dom.book.value='all';dom.method.value='BM25';
const ctx={document:{getElementById:id=>dom[id],createElement:()=>new NodeStub()},
  Option:class{constructor(text,value){this.value=value}},location:{hash:''},window:{}};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],ctx);
assert.equal(dom.results.children.length,3);
for(const pill of dom.ideas.children){pill.onclick();assert.equal(dom.results.children.length,3)}
dom.query.value='zzxqzzxq';dom.form.onsubmit({preventDefault(){}});
assert.equal(dom.heading.textContent,'No results');
ctx.location.hash='#compare';ctx.window.onhashchange();
assert(dom.live.hidden && !dom.comparison.hidden);
for(const book of data.books){
  dom.subject.value=book;dom.subject.onchange();
  for(const topic of dom.topic.children)for(const style of ['direct','paraphrase','scenario']){
    dom.topic.value=topic.value;dom.style.value=style;dom.topic.onchange();
    assert.equal(dom.models.children.length,6);
    for(const button of dom.models.children){button.onclick();assert.equal(dom.results.children.length,3)}
  }
}
console.log('Bundled search, examples, tab switch and comparison handlers passed.');
