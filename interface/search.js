// Local keyword scoring. All books share corpus statistics, as in the notebook.
function buildIndex(data) {
  const n=data.docs.length, lengths=new Float64Array(n), norms=new Float64Array(n);
  const stop=new Set(data.stop);
  const words=text=>(text.toLowerCase().match(/[a-z][a-z0-9_]+|\d+(?:\.\d+)?/g)||[]).filter(t=>!stop.has(t));
  const idf=post=>1+Math.log((n+1)/(1+post.length/2));
  for (const post of Object.values(data.terms)) {
    const weight=idf(post);
    for(let j=0;j<post.length;j+=2){
      const i=post[j], freq=post[j+1];
      lengths[i]+=freq;
      norms[i]+=((1+Math.log(freq))*weight)**2;
    }
  }
  const avg=lengths.reduce((a,b)=>a+b,0)/n;
  function search(text, method, scope='all'){
    const scores=new Float64Array(n), q=new Map();
    for(const w of words(text)) q.set(w,(q.get(w)||0)+1);
    let qnorm=0;
    for(const [w,count] of q) {
      if(!Object.prototype.hasOwnProperty.call(data.terms,w)) continue;
      const p=data.terms[w], df=p.length/2, iw=idf(p), qw=iw*(1+Math.log(count));
      const bm=Math.log1p((n-df+0.5)/(df+0.5));
      qnorm+=qw*qw;
      for(let j=0;j<p.length;j+=2){
        const i=p[j], f=p[j+1];
        scores[i]+=method==='BM25'?bm*2.5*f/(f+1.5*(.25+.75*lengths[i]/avg)):qw*iw*(1+Math.log(f));
      }
    }
    const pages=new Map();
    for(let i=0;i<n;i++){
      if(scores[i]<=0)continue;
      const [book,page]=data.docs[i];
      if(scope!=='all' && data.books[book]!==scope)continue;
      const key=book+':'+page;
      const score=method==='BM25'?scores[i]:scores[i]/Math.sqrt(norms[i]*qnorm);
      if(!pages.has(key)||pages.get(key)[1]<score)pages.set(key,[i,score]);
    }
    return [...pages.values()].sort((a,b)=>b[1]-a[1]||a[0]-b[0]).slice(0,20);
  }
  return {search,words};
}
if(typeof module!=='undefined')module.exports=buildIndex;
