/* ---------- AI 출력 탭 (데이터 OP는 위에서 정의, 원본은 data/output.json) ---------- */
(function(){
  const O=OP;
  const esc=(s:unknown)=>String(s==null?"–":s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  const ea=(s:unknown)=>esc(s).replace(/"/g,"&quot;");
  // 표 만들기: cols 머리글, rows 칸(이미 글자 처리가 끝난 HTML), numFrom 번째 칸부터 숫자 칸
  const table=(cols:string[],rows:string[][],numFrom=99)=>`<tr>${cols.map(c=>`<th>${esc(c)}</th>`).join("")}</tr>`+
    rows.map(r=>`<tr>${r.map((v,i)=>`<td class="${i>=numFrom?"n":""}">${v}</td>`).join("")}</tr>`).join("");
  const R=O.results;

  // 줄어든 시간 숫자만 노랑으로 (예: "1.59초에서 1.35초로 줄었습니다")
  const h=esc(O.headline).replace(/(\d+(?:\.\d+)?초)(로 줄었습니다)/,'<span class="up">$1</span>$2');
  byId("op-hero").innerHTML=`${h}<small>${esc(O.subtitle)}</small>`;
  const kc=[TEAL,BRONZE,VIOLET,TEAL];
  byId("op-kpis").innerHTML=O.stats.map((k,i)=>`<div class="card kpi"><div class="big" style="color:${kc[i%4]}">${esc(k.value)}</div><div class="lab">${esc(k.label)}</div><div class="lab" style="color:var(--muted)">${esc(k.detail)}</div></div>`).join("");
  byId("op-note").textContent=O.note;
  byId("op-lg0t").textContent=O.chart_results.series[0].name;
  byId("op-lg1t").textContent=O.chart_results.series[1].name;

  // 점 비교 그래프: 줄(지표)마다 눈금이 따로. 이전 → 개선 점 두 개를 선으로 잇는다.
  (function(){
    const C=O.chart_results, cols=[BRONZE,TEAL];
    const W=980,rowH=78,T=14,LX=330,RX=W-50,rows=C.x.length,H=T+rowH*rows+6;
    let s=`<svg class="ch" viewBox="0 0 ${W} ${H}" role="img" aria-label="이전 버전과 개선본 비교">`;
    C.x.forEach((name,i)=>{
      const unit=C.units[i], pctMetric=unit==="%";
      const a=C.series[0].values[i], b=C.series[1].values[i];
      const max=pctMetric?100:Math.max(a,b)*1.3, y=T+rowH*i+36;
      const px=(v:number)=>LX+(RX-LX)*(v/max);
      const better=pctMetric?"높을수록 좋음":"낮을수록 좋음";
      s+=`<text class="lab" x="0" y="${y-6}" style="font-weight:700;font-size:15px">${esc(name)}</text>`;
      s+=`<text class="tick" x="0" y="${y+14}" style="font-size:12px">${esc(C.description[i])} · ${better}</text>`;
      s+=`<line class="ax" x1="${LX}" x2="${RX}" y1="${y}" y2="${y}"/>`;
      [0,0.5,1].forEach(f=>{const v=max*f; s+=`<line class="gl" x1="${px(v)}" x2="${px(v)}" y1="${y-6}" y2="${y+6}"/><text class="tick" x="${px(v)}" y="${y+24}" text-anchor="middle" style="font-size:11px">${pctMetric?Math.round(v):v.toFixed(1)}${esc(unit)}</text>`;});
      s+=`<line x1="${px(a)}" x2="${px(b)}" y1="${y}" y2="${y}" stroke="var(--axis)" stroke-width="3"/>`;
      [a,b].forEach((v,k)=>{
        const goodSide=k===1;  // 개선본 쪽 값은 위, 이전 값은 아래에 적어 겹치지 않게 함
        s+=`<circle class="ring" cx="${px(v)}" cy="${y}" r="8" fill="${cols[k]}"/>`;
        s+=`<text class="val" x="${px(v)}" y="${goodSide?y-14:y+34}" text-anchor="middle" style="font-size:14px">${v}${esc(unit)}</text>`;
        s+=`<circle cx="${px(v)}" cy="${y}" r="16" fill="transparent" data-t="${ea(C.series[k].name)}<br>${ea(name)} <b>${v}${ea(unit)}</b>"/>`;
      });
    });
    s+=`</svg>`; const el=byId("op-dots"); el.innerHTML=s; bindTips(el);
  })();

  // 버전별 전체 숫자 (칸마다 좋은 값은 노랑)
  (function(){
    const sec=(ms:number)=>(ms/1000).toFixed(1)+"초";
    const S=O.setup;
    const cols:[string,(r:OpResult)=>number,(r:OpResult)=>string,1|-1][]=[
      [`일반 질문 정답 (${S.direct_questions}개 중)`,r=>r.direct_correct,r=>r.direct_correct+"개",1],
      [`2초 안 답변 (${S.total_questions}개 중)`,r=>r.within_2s,r=>r.within_2s+"개",1],
      ["총 생성 시간",r=>r.total_ms,r=>sec(r.total_ms),-1],
      ["출력 토큰 합계",r=>r.output_tokens,r=>r.output_tokens.toLocaleString("ko-KR")+"개",-1],
      ["평균 답변 시간",r=>r.mean_seconds,r=>r.mean_seconds.toFixed(2)+"초",-1],
      ["평균 출력 토큰",r=>r.mean_output_tokens,r=>r.mean_output_tokens.toFixed(1)+"개",-1]];
    const best=cols.map(([,get,,dir])=>{const vs=R.map(get); return dir>0?Math.max(...vs):Math.min(...vs);});
    byId("op-res").innerHTML=table(["버전",...cols.map(c=>c[0])],
      R.map(r=>[esc(r.name),...cols.map(([,get,show],i)=>`<span class="${get(r)===best[i]&&new Set(R.map(get)).size>1?"up":""}">${show(r)}</span>`)]),1);
  })();

  // 측정 환경 + 계산 방법
  (function(){
    const S=O.setup;
    byId("op-setup").innerHTML=table(["항목","값"],[
      ["AI 모델",esc(S.model+" ("+S.quantization+")")],["장치",esc(S.device)],["실행 도구",esc(S.runtime)],
      ["컨텍스트 길이",esc(S.context_length)],["등장인물",esc(S.characters+"명")],["장",esc(S.chapter+"장")],
      ["일반 질문",esc(S.direct_questions+"개")],["전체 질문",esc(S.total_questions+"개")],["반복",esc(S.repeats+"회")]]);
    byId("op-how").innerHTML=[S.criterion,S.timing,S.tokens].map(t=>`<li>${esc(t)}</li>`).join("");
  })();

  // 답변이 달라진 예
  byId("op-ex").innerHTML=table(["질문","기준(정답)","이전 버전","개선본"],
    O.examples.map(e=>[`<b>${esc(e.speaker)}</b> · ${esc(e.question)}`,esc(e.reference),esc(e.before),esc(e.after)]));

  // 플레이하며 고친 문제 (있을 때만)
  (function(){
    const F=O.play_fixes; if(!F) return;
    byId("op-fix-card").hidden=false;
    byId("op-fix-h").textContent=`${F.title} (${F.count}개)`;
    byId("op-fix-sum").textContent=F.summary;
    byId("op-fix-hl").innerHTML=table(["문제","고치기 전","고친 후"],F.highlights.map(h=>[`<b>${esc(h.head)}</b>`,esc(h.before),esc(h.after)]));
    byId("op-fix-groups").innerHTML=F.groups.map(g=>`<details class="more"><summary>${esc(g.name)} (${g.items.length}개)</summary><ul class="take">${g.items.map(t=>`<li>${esc(t)}</li>`).join("")}</ul></details>`).join("");
    byId("op-fix-note").textContent=`${F.note} (${F.author} · ${F.period})`;
  })();

  // 게임 완주 테스트
  (function(){
    const P=O.playthrough;
    byId("op-play-h").textContent=`게임 완주 테스트 (${P.version})`;
    byId("op-play-sum").innerHTML=`${P.runs}판 중 <b>${P.completed}판</b>이 끝까지 갔습니다 (<span class="up">${P.completion_pct}%</span>). 체력이 0이 되어 끝난 판 ${P.hp_depleted}판, 진행이 막힌 판 ${P.blocked}판입니다.`;
    byId("op-play").innerHTML=table(["직업","완주","판 수","완주율"],
      P.by_role.map(r=>{const p=Math.round(100*r.completed/r.runs);
        return [esc(r.role),String(r.completed),String(r.runs),`<span style="display:block;padding:2px 6px;border-radius:4px;background:linear-gradient(90deg,rgba(43,163,168,.45) ${p}%,transparent ${p}%)">${p}%</span>`];}),1);
    byId("op-play-note").textContent=P.note;
  })();
})();
