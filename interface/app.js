const $=id=>document.getElementById(id);
const data=JSON.parse($('corpus').textContent), engine=buildIndex(data);
const titles={deep_learning:'Dive into Deep Learning',psychology:'Introduction to Psychology',python:'Think Python'};
let choice='ANN random';
function element(tag,value,cls){
  const el=document.createElement(tag);
  if(value!==undefined)el.textContent=value;
  if(cls)el.className=cls;
  return el;
}
function cards(rows,q,method){
  const panel=$('results');panel.replaceChildren();
  const matches=new Set(engine.words(q));
  if(!rows.length){panel.append(element('article','No matching terms in this collection. Try a different phrase or choose all three books.'));return}
  rows.slice(0,3).forEach(([id,score],i)=>{
    const [b,p,excerpt]=data.docs[id],article=element('article'),line=element('div',undefined,'source');
    const stats=method==='Hybrid'?score.toFixed(5):score.toFixed(3);
    line.append(element('span','0'+(i+1),'num'),element('b',titles[data.books[b]]),element('span','·  PDF page '+p),element('span','Score '+stats));
    const text=element('p');
    for(const part of excerpt.split(/([a-z][a-z0-9_]+|\d+(?:\.\d+)?)/gi))
      text.append(matches.has(part.toLowerCase())?element('mark',part):part);
    text.append('…');article.append(line,text);panel.append(article);
  });
}
function search(){
  const q=$('query').value.trim(), method=$('method').value;
  const rows=engine.search(q,method,$('book').value);
  $('heading').textContent=rows.length?'Top matching pages':'No results';
  $('status').textContent=method+'  ·  Live search';
  cards(rows,q,method);
}
function compare(){
  const c=data.cases.find(c=>c.topic===$('topic').value&&c.style===$('style').value);
  $('case').replaceChildren(element('strong',c.q),'Reference  ·  '+titles[c.book]+'  /  PDF page '+c.page);
  $('models').replaceChildren();
  for(const [name,[pos]] of Object.entries(c.results.all)){
    const btn=element('button',name,'model'+(choice===name?' on':''));
    btn.setAttribute('aria-pressed',String(choice===name));
    btn.append(element('span','Rank '+(pos||'—')));
    btn.onclick=()=>{choice=name;compare();$('models').children[Object.keys(c.results.all).indexOf(name)].focus({preventScroll:true})};
    $('models').append(btn);
  }
  $('heading').textContent=choice+' results';
  $('status').textContent='Saved run  ·  All books';
  cards(c.results.all[choice][1],c.q,choice);
}
function topics(){
  const book=$('subject').value;
  const list=data.cases.filter(c=>c.book===book&&c.style==='direct').map(c=>c.topic);
  $('topic').replaceChildren(...list.map(t=>new Option(t,t)));
  if(book==='deep_learning')$('topic').value='Dropout';
  compare();
}
function mode(){
  const test=location.hash==='#compare';
  $('live').hidden=test;$('comparison').hidden=!test;
  $('modeSearch').classList.toggle('on',!test);$('modeCompare').classList.toggle('on',test);
  $('kicker').textContent=test?'126 test questions   /   6 search methods':'3 textbooks   /   4,281 pages';
  $('title').textContent=test?'Which model found the page?':'Find the passage you need.';
  $('lede').textContent=test?'Explore saved rankings from the notebook. Change the wording to see how the same topic ranks.':'Search across deep learning, psychology and Python, or focus on one book.';
  if(test)compare();else search();
}
for(const [label,q] of [['Working memory','How does working memory differ from short-term memory?'],['Dropout','What does dropout do during training and at test time?'],['Python tuples','How are tuples different from lists?']]){
  const button=element('button',label);
  button.onclick=()=>{$('query').value=q;$('book').value='all';search()};
  $('ideas').append(button);
}
$('subject').replaceChildren(...data.books.map(b=>new Option(titles[b],b)));
$('subject').onchange=topics;
$('topic').onchange=$('style').onchange=compare;
$('book').onchange=$('method').onchange=search;
$('query').value='What does the spacing effect tell us about learning?';
$('form').onsubmit=e=>{e.preventDefault();search()};
$('style').value='paraphrase';topics();
window.onhashchange=mode;
mode();
