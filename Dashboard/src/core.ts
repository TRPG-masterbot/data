/* ---------- 공통: 색, 말풍선, 탭 전환 ---------- */
const TEAL="#2ba3a8", BRONZE="#5b7480", VIOLET="#8fd6d8";
const byId=(id:string)=>document.getElementById(id)!;  // id 로 찾는 요소가 반드시 있다고 가정 (없으면 아래 줄에서 에러)
const tip=byId("tip");
function showTip(e:MouseEvent,h:string){ tip.innerHTML=h; tip.style.display="block"; tip.style.left=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8)+"px"; tip.style.top=(e.clientY+14)+"px"; }
function hideTip(){ tip.style.display="none"; }
function bindTips(el:Element){ el.querySelectorAll<HTMLElement>("[data-t]").forEach(n=>{n.addEventListener("mousemove",e=>showTip(e,n.dataset.t!));n.addEventListener("mouseleave",hideTip);}); }
const f2=(v:number)=>v.toFixed(2), pct=(v:number)=>Math.round(v*100)+"%";
const grid=(W:number,L:number,Rr:number,yv:number,txt?:unknown,align?:unknown)=>`<line class="${txt?'gl':'ax'}" x1="${L}" x2="${W-Rr}" y1="${yv}" y2="${yv}"/>`;

/* ---------- 탭 전환 ---------- */
function goTab(name:string){
  document.querySelectorAll<HTMLElement>("section.tab").forEach(s=>s.hidden = s.id!=="tab-"+name);
  document.querySelectorAll<HTMLElement>("nav.tabs button").forEach(b=>b.setAttribute("aria-selected", String(b.dataset.tab===name)));
  try{ history.replaceState(null,"","#"+name); }catch(e){}
  window.scrollTo(0,0);
}
document.querySelectorAll<HTMLElement>("nav.tabs button").forEach(b=>b.addEventListener("click",()=>goTab(b.dataset.tab!)));
document.querySelectorAll<HTMLElement>("[data-go]").forEach(b=>b.addEventListener("click",()=>goTab(b.dataset.go!)));

/* ---------- 공통: 문제 사례 카드 (증상 · 원인 · 고침 · 배운 점) ---------- */
function caseHtml(c:CaseInfo){
  const e=(t:string)=>t.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  const row=(k:string,v:string)=>`<tr><th style="width:84px;white-space:nowrap">${k}</th><td>${e(v)}</td></tr>`;
  return `<h2>사례: ${e(c.title)}</h2><div class="scroll"><table>${row("증상",c.symptom)}${row("원인",c.cause)}${row("고침",c.fix)}${row("배운 점",c.lesson)}</table></div>`;
}
