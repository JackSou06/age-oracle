// Browser-only inference for GitHub Pages. BO is run offline in Python;
// the deployment serves its observed winner and original experiment records.
type Policy = {threshold:number;diversity:number;cost:number;max_questions:number;estimator:string};
type Question = {id:string;category:string;question:string;answer_cost:number;likelihood_model:{type:string;peak_age:number;spread:number;floor:number;amplitude:number}};
type Bank = {version:string;questions:Question[];[key:string]:unknown};
type Observation = {question_id:string;answer:string;information_gain:number};
type Session = {id:string;version:number;created:number;bank_version:string;history:Observation[]};
type Artifact = {policy:Policy;source:string};
const ages=Array.from({length:61},(_,i)=>i+10);
const prefix='age-oracle-pages:';
const dot=(a:number[],b:number[])=>a.reduce((s,v,i)=>s+v*b[i],0);
const binaryEntropy=(p:number)=>{p=Math.max(1e-12,Math.min(1-1e-12,p));return -p*Math.log2(p)-(1-p)*Math.log2(1-p);};
let resources:Promise<{bank:Bank;artifact:Artifact;likelihood:number[][];conditional:number[][]}>|undefined;
async function data<T>(name:string):Promise<T>{
  const response=await fetch(new URL(`./data/${name}`,location.href));
  if(!response.ok)throw new Error('網站資料載入失敗，請重新整理。');
  return response.json();
}
function load(){
  if(!resources)resources=Promise.all([data<Bank>('questions.json'),data<Artifact>('deployed_policy.json')]).then(([bank,artifact])=>{
    if(artifact.policy.threshold!==.95||artifact.policy.max_questions!==40||artifact.policy.estimator!=='median')throw new Error('部署策略不符95%／40題規則。');
    const likelihood=bank.questions.map(q=>ages.map(a=>{
      const m=q.likelihood_model,z=(a-m.peak_age)/m.spread;
      return m.floor+m.amplitude*(m.type==='gaussian_peak'?Math.exp(-.5*z*z):1/(1+Math.exp(-z)));
    }));
    return {bank,artifact,likelihood,conditional:likelihood.map(row=>row.map(binaryEntropy))};
  });
  return resources;
}
function readSession(id:string,bankVersion:string):Session{
  const raw=sessionStorage.getItem(prefix+id);
  if(!raw)throw new Error('遊戲已過期，請重新開始。');
  const session:Session=JSON.parse(raw);
  if(session.bank_version!==bankVersion||Date.now()-session.created>3600000)throw new Error('遊戲已過期，請重新開始。');
  return session;
}
export async function pagesRequest(path:string,body?:unknown):Promise<unknown>{
  const {bank,artifact,likelihood,conditional}=await load();
  if(path==='/health'){
    const {questions,...model}=bank;
    return {status:'ok',question_count:questions.length,model,policy:artifact.policy,strategy_source:artifact.source};
  }
  if(path==='/experiments/results')return data('benchmark.json');
  function state(session:Session){
    let posterior=ages.map(()=>1/61);
    const used=new Set<string>();
    for(const h of session.history){
      const index=bank.questions.findIndex(q=>q.id===h.question_id);
      if(index<0)throw new Error('題庫已更新，請重新開始。');
      used.add(h.question_id);
      if(h.answer!=='unknown'){
        posterior=posterior.map((p,a)=>p*(h.answer==='yes'?likelihood[index][a]:1-likelihood[index][a]));
        const total=posterior.reduce((a,b)=>a+b,0);
        posterior=posterior.map(p=>p/total);
      }
    }
    let cumulative=0;
    const cdf=posterior.map(p=>cumulative+=p);
    const predictedIndex=cdf.findIndex(p=>p>=.5), predicted=ages[predictedIndex];
    const confidence=posterior.reduce((sum,p,i)=>sum+(Math.abs(ages[i]-predicted)<=2?p:0),0);
    const reason=confidence>=.95?'confidence':used.size>=bank.questions.length?'bank_exhausted':session.history.length>=40?'question_limit':null;
    const gains=likelihood.map((row,q)=>Math.max(0,binaryEntropy(dot(posterior,row))-dot(posterior,conditional[q])));
    const available=bank.questions.map((q,i)=>used.has(q.id)?-1:i).filter(i=>i>=0);
    const maxGain=Math.max(1e-12,...available.map(i=>gains[i]));
    const recent=session.history.slice(-5).map(h=>bank.questions.find(q=>q.id===h.question_id)!.category);
    let best=-1,bestScore=-Infinity;
    if(!reason)for(const i of available){
      const q=bank.questions[i];
      const diversity=recent.length?recent.filter(c=>c!==q.category).length/recent.length:0;
      const score=gains[i]/maxGain+artifact.policy.diversity*diversity-artifact.policy.cost*q.answer_cost;
      if(score>bestScore){best=i;bestScore=score;}
    }
    const q=best>=0?bank.questions[best]:null;
    const effective=session.history.filter(h=>h.answer!=='unknown').length;
    return {id:session.id,version:session.version,done:reason!==null,selection:'adaptive',bank_version:bank.version,
      can_undo:session.history.length>0,question_bank_size:bank.questions.length,
      question:q?{id:q.id,category:q.category,question:q.question}:null,
      question_count:session.history.length,effective_answers:effective,policy:artifact.policy,
      predicted_age:effective?predicted:null,confidence,confidence_met:confidence>=.95,
      credible_interval:[.025,.975].map(t=>ages[Math.max(0,cdf.findIndex(p=>p>=t))]),
      entropy:-posterior.reduce((sum,p)=>sum+p*Math.log2(Math.max(p,1e-300)),0),
      next_information_gain:best>=0?gains[best]:null,ages,posterior,history:session.history.slice(),stop_reason:reason};
  }
  const input=(body??{}) as Record<string,unknown>;
  if(path==='/game/start'){
    if(Object.keys(input).length)throw new Error('策略由系統設定。');
    // Retain only the current game in this tab.
    Object.keys(sessionStorage).filter(k=>k.startsWith(prefix)).forEach(k=>sessionStorage.removeItem(k));
    const session:Session={id:crypto.randomUUID(),version:0,created:Date.now(),bank_version:bank.version,history:[]};
    sessionStorage.setItem(prefix+session.id,JSON.stringify(session));
    return state(session);
  }
  const match=path.match(/^\/game\/([^/]+)(?:\/(answer|undo|result))?$/);
  if(!match)throw new Error('找不到頁面。');
  const session=readSession(match[1],bank.version);
  const current=state(session);
  if(!match[2])return current;
  if(match[2]==='result'){
    if(!current.done)throw new Error('遊戲尚未結束。');
    return current;
  }
  if(input.version!==session.version)throw new Error('答案版本已更新，請重新載入。');
  if(match[2]==='undo'){
    if(!session.history.length)throw new Error('沒有可撤回的答案。');
    session.history.pop();
  }else{
    if(current.done||input.question_id!==current.question?.id||!['yes','no','unknown'].includes(String(input.answer)))throw new Error('答案與目前題目不符。');
    session.history.push({question_id:String(input.question_id),answer:String(input.answer),information_gain:current.next_information_gain!});
  }
  session.version++;
  sessionStorage.setItem(prefix+session.id,JSON.stringify(session));
  return state(session);
}
