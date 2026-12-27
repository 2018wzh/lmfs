"use strict";
const el=id=>document.getElementById(id), show=(id,v)=>el(id).textContent=v;
const types={arc:"彩色网格推理",picture:"看图猜词",poem:"诗经",riddle:"脑筋急转弯",math:"数学",code:"Python",cast:"猜角色",object:"猜物"};
const phases={sync_error:"回执缺失或偏差超限",lobby:"候场",preview:"读题",buzz:"抢答中",answer:"作答中",judge:"等待裁判",result:"本题已判",finished:"比赛结束",aborted:"已终止"};
const labels={generated:"已抽取 16 题",retry:"重新读题",sync_error:"同步异常",join:"入场",leave:"断线",start:"开赛",buzz_open:"开放抢答",buzz:"抢到",no_buzz:"无人抢答 · 两队各扣 5 分",pick:"选格",help:"求助",ask:"提问",answer:"提交",timeout:"超时",correct:"正确",wrong:"错误或超时",yes:"是",no:"不是",inappropriate:"问题不合适",next:"推进",abort:"终止"};
let mid="", state=null, busy=false, end=null;
function save(data,name){
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
const access=new URLSearchParams(location.hash.slice(1)).get("access");
if(access){sessionStorage.setItem("judge",access);history.replaceState(null,"",location.pathname)}
const seat=sessionStorage.getItem("arenaSeat")||Array.from(crypto.getRandomValues(new Uint8Array(24)),n=>n.toString(16).padStart(2,"0")).join("");
sessionStorage.setItem("arenaSeat",seat);
const fields=["preview_seconds","buzz_seconds","answer_seconds","code_seconds","help_seconds","receipt_skew_ms"];
function bankName(b){return b==="dev"?"开发题库 · 练习":b==="private"?"正式题库":"自定义题单"}
async function api(path,method="GET",body){
 const r=await fetch("/pk"+path,{method,cache:"no-store",headers:{"X-Arena-Seat":seat,Authorization:"Bearer "+(sessionStorage.getItem("judge")||""),"Content-Type":"application/json"},body:JSON.stringify(body)});
 const d=await r.json();
 if([401,403].includes(r.status))throw Error("请使用裁判启动时输出的专属链接进入");
 if(!r.ok)throw Error(d.error?.message||(typeof d.detail==="string"?d.detail:"请检查端口和计时范围"));
 return d;
}
async function run(fn){
 if(busy)return;
 busy=true;
 try{await fn()}catch(e){show("notice",e.message)}finally{busy=false}
}
function matrixView(id,raw){
 const box=el(id);box.replaceChildren();
 if(!raw)return;
 let rows;
 try{rows=JSON.parse(raw.trim().replace(/^\x60{3}(?:json)?\s*/i,"").replace(/\x60{3}$/,""))}
 catch{return}
 if(!Array.isArray(rows)||!rows.length||rows.length>30||!rows.every(r=>Array.isArray(r)&&r.length>0&&r.length<=30&&r.length===rows[0].length&&r.every(n=>Number.isInteger(n)&&n>=0&&n<=9)))return;
 const colors=["#000000","#0074D9","#FF4136","#2ECC40","#FFDC00","#AAAAAA","#F012BE","#FF851B","#7FDBFF","#870C25"];
 const grid=document.createElement("div");grid.className="matrixView";
 grid.style.gridTemplateColumns="repeat("+rows[0].length+",1fr)";
 for(const row of rows)for(const n of row){
  const cell=document.createElement("span");cell.style.background=colors[n];
  cell.style.color=[3,4,5,7,8].includes(n)?"#081223":"white";cell.textContent=n;grid.append(cell)
 }
 box.append(grid)
}
function render(s){
 if(state && s.rev<state.rev)return;
 end=s.remaining==null||s.paused?null:performance.now()+s.remaining*1000;
 if(s.checks){
  const c=s.checks;
  el("checks").hidden=false;
  show("cases",c.status==="running"?"正在运行 Python 测试…":c.status==="done"?
   c.cases.map(r=>[r.test,r.passed?"通过":"未通过","实际返回 "+r.actual,"期望 "+r.expected,
    r.stdout?"程序输出 "+r.stdout:"",r.error].filter(Boolean).join("\n")).join("\n\n"):c.status)
 }else if(s.phase)el("checks").hidden=true;
 if(s.rev===state?.rev)return;
 state=s;
 const done=["finished","aborted"].includes(s.phase);
 el("fields").disabled=!done;
 el("generate").disabled=s.phase!=="lobby"||s.ready||s.online.length!==2;
 el("generate").textContent=s.ready?"已生成 16 题":"2　生成题目";
 el("start").disabled=s.phase!=="lobby"||!s.ready||s.online.length!==2;
 show("bank",bankName(s.bank));
 el("export").disabled=false;el("abort").disabled=done;
 for(const t of ["A","B"]){
  const box=el(t);box.replaceChildren();
  for(const [tag,v] of [["span",t+" 队 "+s.ports[t]+" · "+(s.online.includes(t)?"在线":"离线")],["strong",s.score[t]],["small","已求助 "+s.used[t]+" 次 · 免费剩余 "+Math.max(0,2-s.used[t])]]){
   const n=document.createElement(tag);n.textContent=v;box.append(n)
  }
 }
 show("phase",s.paused?"断线暂停":phases[s.phase]);
 show("meta",s.number+" / 16  "+(s.kind?types[s.kind]+" · "+s.points+" 分":""));
 const noBuzz=s.phase==="result"&&s.events.some(e=>e.number===s.number&&e.action==="no_buzz");
 show("turn",noBuzz?labels.no_buzz:s.active&&["answer","judge"].includes(s.phase)? "第 "+s.turn+(s.kind==="object"?" / 20":"")+" 轮 · "+s.active+" 队":s.phase==="buzz"?"等待双方抢答":"");
 const inherited=s.inherited;
 el("handoff").hidden=!inherited;
 show("handoff",inherited?inherited+" 队继承提示 · 继承不加时、不占求助次数"+(s.kind==="math"?" · 请按单选判分":""):"");
 const arc=s.kind==="arc";
 el("rawGrid").hidden=!arc;
 show("matrixText",arc?s.prompt:"");
 matrixView("expectedGrid",arc?s.reference:null);
 matrixView("submittedGrid",arc?s.pending?.text:null);
 show("prompt",arc?s.prompt.split("\n")[0]:s.prompt||(done?"本局已停止":s.online.length===2?(s.ready?"16 道题已准备好，可以开始比赛":"双方已连接，请生成题目"):"等待两队连接"));
 el("pic").hidden=!s.image;
 if(s.image)el("pic").src=s.image;
 el("grid").replaceChildren();
 if(s.kind==="cast"){
  el("picture").style.cssText=s.image?"":"width:300px;height:300px";
  for(let i=1;i<=9;i++){const n=document.createElement("div");n.textContent=s.tiles.includes(i)?"":i;el("grid").append(n)}
 }else el("picture").style.cssText="";
 el("reference").hidden=!s.number;show("ref",(s.reference||"无参考答案")+"\n"+Object.entries(s.hint).filter(([t])=>t!==s.inherited||s.kind==="cast").map(([t,h])=>t+(t===inherited?" 继承或追加提示 · ":" 求助 · ")+h).join("\n"));
 const p=s.pending;
 el("review").hidden=!p;
 if(p){show("label",s.active+" 队 · "+(s.kind==="object"&&p.type!=="timeout"?"本轮提交":labels[p.type]));show("answer",p.text||"未按时提交");el("copy").hidden=!p.text}
 const box=el("actions");box.replaceChildren();
 function btn(k,text,bad=false){
  const b=document.createElement("button");b.textContent=text;b.className=bad?"danger":"";
  b.onclick=()=>decide(k,s.rev);box.append(b)
 }
 if(s.phase==="sync_error"&&s.online.length===2)btn("retry","重新同步本题 · "+s.timing.preview_seconds+" 秒");

 const object=s.kind==="object";
 const chat=el("chat");chat.replaceChildren();
 chat.hidden=!object;
 if(object){
  for(const e of s.events.filter(e=>e.number===s.number&&e.submitted_as)){
   const row=document.createElement("div");
   row.textContent=e.turn+" · "+e.team+" 队　"+(e.value||"超时")+"　→ "+labels[e.action]+(e.unresolved?" · 满 20 轮未猜中，双方各 −5":"");
   chat.append(row)
  }
  if(!chat.childElementCount)chat.hidden=true;
  chat.scrollTop=chat.scrollHeight;
 }
 if(s.phase==="judge"&&s.online.length===2&&p.type!=="timeout"){
  if(object&&p.type!=="timeout"){
   const line=document.createElement("strong");
   line.textContent=s.turn===20?"最后一轮 · 未猜中双方各扣 5 分":"回应提问 · 不扣分，换另一队作答";
   box.append(line);
   btn("yes","是");btn("no","不是");btn("inappropriate","问题不合适");
   const title=document.createElement("strong");title.textContent="判定猜测";box.append(title)
  }
  btn("correct","判 "+s.active+" 正确  +"+s.points);
   btn("wrong",("判 "+s.active+" 错误")+(object?(s.turn===20?" · 双方各 −5":" · 不扣分"):" −5"),true)
 }

 show("log",s.events.slice().reverse().map(e=>"第 "+e.number+" 题   "+(e.team||"")+" "+labels[e.action]+(e.unresolved?" · 满 20 轮未猜中，双方各 −5":"")+"    "+e.score.A+" : "+e.score.B+(e.inherited?" · "+e.inherited+" 队继承提示（不加时）":"")+(e.ack_skew_ms!=null?" · 回执差 "+e.ack_skew_ms+" ms":"")+(!e.submitted_as&&e.value!=null?"\n"+e.value:"")).join("\n\n"));
}
function decide(k,rev){run(async()=>{show("notice","");render(await api("/"+mid+"/"+k+"?rev="+rev,"POST"))})}
async function attach(id){
 const s=await api("/"+id);
 mid=id;state=null;
 for(const t of ["A","B"])el("port"+t).value=s.ports[t];
 for(const name of fields)el(name).value=s.timing[name];
 show("mid","对局 ID · "+id);show("notice","");render(s)
}
async function init(){
 const current=await api("");
 show("bank",bankName(current.bank));
 if(current.address_hint){
  show("addressHint",current.address_hint);
  for(const t of ["A","B"]){
   const input=el("port"+t);
   input.value="";
   input.placeholder="开发机 IPv4:端口";
  }
 }
 if(current.id)await attach(current.id);
 el("connect").disabled=false;
}
el("settings").onsubmit=e=>{
 e.preventDefault();
 run(async()=>{
  show("notice","正在连接两队…");
  const data={ports:{A:el("portA").value.trim(),B:el("portB").value.trim()}};
  for(const name of fields)data[name]=Number(el(name).value);
  const d=await api("/connect","POST",data);
  await attach(d.id)
 })
};
el("generate").onclick=()=>run(async()=>{
 show("notice","正在抽取并校验 16 道题…");
 const s=await api("/"+mid+"/generate?rev="+state.rev,"POST");
 show("notice","");render(s)
});
el("start").onclick=()=>decide("start",state.rev);
el("abort").onclick=()=>run(async()=>{
 if(!confirm("停止本局？停止后不能继续，可导出记录。"))return;
 const s=await api("/"+mid);
 if(!["finished","aborted"].includes(s.phase))render(await api("/"+mid+"/abort?rev="+s.rev,"POST"));
 else render(s)
});
el("pic").onclick=()=>el("pic").classList.toggle("expanded");
run(init);
el("copy").onclick=()=>run(async()=>{
 if(navigator.clipboard)await navigator.clipboard.writeText(state.pending.text);
 else{
  const r=document.createRange();r.selectNodeContents(el("answer"));
  const sel=getSelection();sel.removeAllRanges();sel.addRange(r);
  if(!document.execCommand("copy"))throw Error("已选中，请按 Ctrl+C")
 }
 show("notice","已复制回答")});
el("export").onclick=()=>run(async()=>save(await api("/"+mid+"/export"),"pk-"+mid+".json"));
setInterval(async()=>{
 if(!mid||busy||["finished","aborted"].includes(state.phase))return;
 const id=mid;
 try{const s=await api("/"+id+"?since="+state.rev);if(mid===id&&!busy)render(s)}
 catch(e){show("notice",e.message)}
},350);
setInterval(()=>show("timer",end===null?"—":(Math.max(0,end-performance.now())/1000).toFixed(1)+" s"),100);
