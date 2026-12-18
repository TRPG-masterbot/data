/* ---------- UI 탭 · 시험 도구 탭 (데이터 UI_D, DEV_D 는 위에서 정의, 원본은 data/ui.json, data/devmode.json) ---------- */
(function(){
  const esc=(s:unknown)=>String(s==null?"–":s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  const kc=[TEAL,BRONZE,VIOLET,TEAL];
  const kpis=(stats:{value:string;label:string;detail:string}[])=>stats.map((k,i)=>`<div class="card kpi"><div class="big" style="color:${kc[i%4]};font-size:${k.value.length>14?"22px":k.value.length>10?"26px":k.value.length>5?"32px":""}">${esc(k.value)}</div><div class="lab">${esc(k.label)}</div><div class="lab" style="color:var(--muted)">${esc(k.detail)}</div></div>`).join("");
  const list=(items:string[])=>items.map(t=>`<li>${esc(t)}</li>`).join("");
  const meta=(d:{author:string;period:string})=>`작성: ${esc(d.author)} · ${esc(d.period)}`;

  // UI
  const U=UI_D;
  byId("ui-hero").innerHTML=`${esc(U.headline)}<small>${esc(U.subtitle)}</small>`;
  byId("ui-kpis").innerHTML=kpis(U.stats);
  byId("ui-meta").innerHTML=meta(U);
  byId("ui-groups").innerHTML=U.groups.map(g=>`<div class="card"><h2>${esc(g.name)}</h2><ul class="take">${list(g.items)}</ul></div>`).join("");
  byId("ui-case").innerHTML=caseHtml(U.case);
  byId("ui-notes").innerHTML=list([U.limits,U.related].filter((t):t is string=>!!t));

  // 시험 도구
  const V=DEV_D;
  byId("dv-hero").innerHTML=`${esc(V.headline)}<small>${esc(V.subtitle)}</small>`;
  byId("dv-kpis").innerHTML=kpis(V.stats);
  byId("dv-meta").innerHTML=meta(V);
  byId("dv-stages").innerHTML=V.stages.map(s=>`<div class="stp"><b>${esc(s.step)} · ${esc(s.name)}</b><ul class="take" style="margin:6px 0 0;padding-left:18px">${list(s.items)}</ul></div>`).join("");
  byId("dv-rules").innerHTML=list(V.rules);
  byId("dv-case").innerHTML=caseHtml(V.case);
})();
