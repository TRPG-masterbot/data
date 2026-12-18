"use strict";
/* ---------- 시나리오 RAG 탭 (데이터 D는 base.html 에서 정의) ---------- */
/* ---------- 검색 방식 실험 ---------- */
(function () {
    const R = D.search;
    const get = (m, f) => R.find(r => r.method === m && r.filter === f);
    const A = get("카드(기준)", true), B = get("카드(기준)", false), NB = get("500자 겹침100", false);
    const naiveOn = R.filter(r => /자 겹침/.test(r.method) && r.filter), naiveOff = R.filter(r => /자 겹침/.test(r.method) && !r.filter);
    const bestNaive = [...naiveOn].sort((a, b) => b.hit3 - a.hit3)[0];
    byId("hero").innerHTML =
        `카드 단위로 나누고 필터를 쓰면, 정답 카드를 3등 안에 찾는 비율이 <span class="up">${pct(A.hit3)}</span>입니다. 글자 수로 자르면 ${pct(bestNaive.hit3)}에 그쳤습니다.
     <small>질문 120개 · 같은 임베딩 모델(multilingual-e5-small) · 방식만 바꿔 비교</small>`;
    const kp = [[pct(A.hit3), "카드 + 필터: 3등 안에 정답", TEAL],
        [pct(bestNaive.hit3), "글자 수 방식 최고 (" + bestNaive.method + ", 필터 있음)", BRONZE],
        ["+" + Math.round((A.hit3 - NB.hit3) * 100) + "%p", "글자 수(500자) → 카드 + 필터로 바꾼 향상 폭", VIOLET]];
    byId("kpis").innerHTML = kp.map(k => `<div class="card kpi"><div class="big" style="color:${k[2]}">${k[0]}</div><div class="lab">${k[1]}</div></div>`).join("");
    // 개선 단계 줄그래프
    (function () {
        const st = [["① 글자 수 방식\n(500자·겹침 100)", NB], ["② 카드로 나눔", B], ["③ 카드 + 필터", A]];
        const ser = [["Hit@1", "hit1", TEAL, 26], ["Hit@3", "hit3", BRONZE, -14], ["MRR", "mrr", VIOLET, 24]];
        const W = 980, H = 360, L = 48, Rr = 50, T = 20, Bt = 64, iw = W - L - Rr, ih = H - T - Bt;
        const x = (i) => L + iw * (i / (st.length - 1)), y = (v) => T + ih - v * ih, an = (i) => i == 0 ? 'start' : (i == st.length - 1 ? 'end' : 'middle');
        let s = `<svg class="ch" viewBox="0 0 ${W} ${H}" role="img" aria-label="개선 단계별 점수">`;
        for (let v = 0; v <= 1.0001; v += 0.2)
            s += `<line class="${v ? 'gl' : 'ax'}" x1="${L}" x2="${W - Rr}" y1="${y(v)}" y2="${y(v)}"/><text class="tick" x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${v.toFixed(1)}</text>`;
        st.forEach((a, i) => a[0].split("\n").forEach((ln, k) => s += `<text class="lab" x="${x(i)}" y="${T + ih + 24 + k * 17}" text-anchor="${an(i)}">${ln}</text>`));
        ser.forEach(([nm, key, col, dy]) => {
            s += `<path d="${st.map((a, i) => (i ? 'L' : 'M') + x(i) + ',' + y(a[1][key])).join(' ')}" fill="none" stroke="${col}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>`;
            st.forEach((a, i) => {
                const v = a[1][key];
                s += `<circle class="ring" cx="${x(i)}" cy="${y(v)}" r="6" fill="${col}"/>`;
                s += `<text class="val" x="${x(i)}" y="${y(v) + dy}" text-anchor="${an(i)}" style="font-size:14px">${f2(v)}</text>`;
                s += `<circle cx="${x(i)}" cy="${y(v)}" r="14" fill="transparent" data-t="${nm} · ${a[0].replace('\n', ' ')}<br><b>${f2(v)}</b>"/>`;
            });
        });
        s += `</svg>`;
        const el = byId("steps");
        el.innerHTML = s;
        bindTips(el);
    })();
    // 방식별 막대
    const order = ["카드(기준)", "카드(머리말 없음)", "200자 겹침0", "200자 겹침50", "500자 겹침0", "500자 겹침100"];
    const names = { "카드(기준)": "카드", "카드(머리말 없음)": "카드\n(머리말 뺌)", "200자 겹침0": "200자\n겹침 0", "200자 겹침50": "200자\n겹침 50", "500자 겹침0": "500자\n겹침 0", "500자 겹침100": "500자\n겹침 100" };
    const metrics = [["Hit@1", "hit1"], ["Hit@3", "hit3"], ["MRR", "mrr"]];
    let cur = "hit3";
    function bars() {
        const W = 980, H = 380, L = 48, Rr = 10, T = 20, Bt = 62, iw = W - L - Rr, ih = H - T - Bt, gw = iw / order.length, bw = 44, gap = 3, y = (v) => T + ih - v * ih;
        let s = `<svg class="ch" viewBox="0 0 ${W} ${H}" role="img" aria-label="방식별 비교">`;
        for (let v = 0; v <= 1.0001; v += 0.2)
            s += `<line class="${v ? 'gl' : 'ax'}" x1="${L}" x2="${W - Rr}" y1="${y(v)}" y2="${y(v)}"/><text class="tick" x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${v.toFixed(1)}</text>`;
        order.forEach((m, i) => {
            const cx = L + gw * i + gw / 2;
            [[false, BRONZE, -1, "필터 없음"], [true, TEAL, 1, "필터 있음"]].forEach(([fl, col, d, lab]) => {
                const r = get(m, fl);
                if (!r)
                    return;
                const v = r[cur], x = cx + (d < 0 ? -bw - gap / 2 : gap / 2), yy = y(v);
                s += `<path d="M${x},${T + ih} V${yy + 5} Q${x},${yy} ${x + 5},${yy} H${x + bw - 5} Q${x + bw},${yy} ${x + bw},${yy + 5} V${T + ih} Z" fill="${col}"/>`;
                s += `<text class="val" x="${x + bw / 2}" y="${yy - 7}" text-anchor="middle">${f2(v)}</text>`;
                s += `<rect x="${x - 2}" y="${T}" width="${bw + 4}" height="${ih}" fill="transparent" data-t="${names[m].replace('\n', ' ')} · ${lab}<br>${metrics.find(a => a[1] === cur)[0]} <b>${f2(v)}</b>"/>`;
            });
            names[m].split("\n").forEach((ln, k) => s += `<text class="lab" x="${cx}" y="${T + ih + 22 + k * 16}" text-anchor="middle" ${i < 2 ? 'style="font-weight:700"' : ''}>${ln}</text>`);
        });
        s += `</svg>`;
        const el = byId("bars");
        el.innerHTML = s;
        bindTips(el);
    }
    const chips = byId("chips");
    chips.innerHTML = metrics.map(m => `<button class="chip" data-k="${m[1]}" aria-pressed="${m[1] === cur}">${m[0]}</button>`).join("");
    chips.addEventListener("click", e => { const b = e.target.closest(".chip"); if (!b)
        return; cur = b.dataset.k; chips.querySelectorAll(".chip").forEach(c => c.setAttribute("aria-pressed", String(c.dataset.k === cur))); bars(); });
    bars();
    const c1 = get("카드(머리말 없음)", true), gain = (a, b, k) => Math.round((a[k] - b[k]) * 100);
    (function () {
        const off = R.filter(r => /자 겹침/.test(r.method) && !r.filter), bestOff = Math.max(...off.map(r => r.hit3));
        const gp = (a, b, k) => ((a[k] - b[k]) * 100).toFixed(1);
        const L = D.leaks, rawOn = D.raw.find(r => r.filter), rawOff = D.raw.find(r => !r.filter);
        const lkOn = L.find(l => l.corpus.startsWith("원본") && l.filter), lkOff = L.find(l => l.corpus.startsWith("원본") && !l.filter);
        byId("take").innerHTML = [
            `<b>카드로 나누는 것 자체가 효과적입니다.</b> 필터 없이 비교해도 카드는 Hit@3 ${pct(B.hit3)}로, 글자 수 방식(최대 ${pct(bestOff)})보다 높습니다.`,
            `<b>필터를 켜면 카드 방식이 크게 오릅니다.</b> Hit@1이 ${gp(A, B, "hit1")}%p, Hit@3이 ${gp(A, B, "hit3")}%p 올랐습니다. 글자 수 방식은 오른 폭이 작거나 들쭉날쭉합니다.`,
            `<b>머리말 "[종류] 방 이름"의 영향은 엇갈립니다.</b> 있으면 Hit@3은 ${gp(A, c1, "hit3")}%p 높지만, Hit@1은 ${Math.abs(Number(gp(c1, A, "hit1")))}%p 낮습니다. 결론을 내리지 않았습니다.`,
            `<b>청크 크기(200 대 500)와 겹침은 일정한 규칙이 없었습니다.</b> 이쪽도 결론을 내리지 않았습니다.`,
            `<b>원본 파일은 정답을 비슷하게 찾지만 스포 정보도 함께 가져옵니다.</b> 필터를 켜도 상위 3개 중 하나라도 GM 내용이 섞인 질문이 ${D.spoil["원본"]["필터있음"].k3["스포 질문"]}/${D.spoil.n}개(${pct(D.spoil["원본"]["필터있음"].k3["스포 질문"] / D.spoil.n)})였고, 정제한 카드는 0개입니다.`
        ].map(t => `<li>${t}</li>`).join("");
    })();
    const cols = ["hit1", "hit3", "mrr"], mx = {};
    cols.forEach(k => mx[k] = Math.max(...R.map(r => r[k])));
    byId("tbl").innerHTML = `<tr><th>방식</th><th>필터</th><th>청크 수</th><th>Hit@1</th><th>Hit@3</th><th>MRR</th></tr>` +
        order.flatMap(m => [false, true].map(fl => get(m, fl))).filter((r) => Boolean(r)).map(r => `<tr class="${r.method.startsWith('카드') ? 'cardrow' : ''}"><td>${r.method}</td><td>${r.filter ? '있음' : '없음'}</td><td class="n">${r.chunks}</td>` +
            cols.map(k => `<td class="n ${Math.abs(r[k] - mx[k]) < 1e-9 ? 'best' : ''}">${f2(r[k])}</td>`).join("") + `</tr>`).join("");
})();
/* ---------- 120문제 구성 / 원본 vs 정제 ---------- */
(function () {
    const pct1 = (v) => (v * 100).toFixed(1) + "%", f3 = (v) => v.toFixed(3);
    const S = D.subsets, key = "카드(기준)|on", keyoff = "카드(기준)|off";
    const order = [["전체 120", "전체 120"], ["기존 40 (팀 작성)", "기존 40 (팀 작성)"], ["나머지 80 (기존5 + Claude 75)", "기존 5 + Claude 75"], ["Claude 작성 75", "Claude 작성 75만"]];
    byId("tbl-sub").innerHTML = `<tr><th>문제 묶음</th><th>문제 수</th><th>필터</th><th>Hit@1</th><th>Hit@3</th><th>MRR</th></tr>` +
        order.flatMap(([k, lab]) => [[false, S[keyoff][k]], [true, S[key][k]]].map(([fl, r], i) => `<tr class="${i ? 'cardrow' : ''}"><td>${i ? "" : lab}</td><td class="n">${i ? "" : r.n}</td><td>${fl ? "있음" : "없음"}</td><td class="n">${f3(r.hit1)}</td><td class="n">${f3(r.hit3)}</td><td class="n">${f3(r.mrr)}</td></tr>`)).join("");
    const SP = D.spoil, N = SP.n, all = D.search.concat(D.raw);
    const rowsA = [["정제 카드 (현재 방식)", "카드(기준)", false, SP["정제"]["필터없음"]], ["정제 카드 (현재 방식)", "카드(기준)", true, SP["정제"]["필터있음"]],
        ["원본 scenario.jsonl", "원본 scenario.jsonl", false, SP["원본"]["필터없음"]], ["원본 scenario.jsonl", "원본 scenario.jsonl", true, SP["원본"]["필터있음"]]];
    byId("tbl-raw").innerHTML = `<tr><th>검색 대상</th><th>카드 수</th><th>필터</th><th>Hit@1</th><th>Hit@3</th><th>MRR</th><th>상위 3개에 스포가<br>섞인 질문</th></tr>` +
        rowsA.map(([lab, m, fl, sp], i) => {
            const r = all.find(x => x.method === m && x.filter === fl), s3 = sp.k3["스포 질문"];
            return `<tr class="${lab.startsWith('정제') ? 'cardrow' : ''}"><td>${i % 2 ? "" : lab}</td><td class="n">${i % 2 ? "" : r.chunks}</td><td>${fl ? "있음" : "없음"}</td><td class="n">${f3(r.hit1)}</td><td class="n">${f3(r.hit3)}</td><td class="n">${f3(r.mrr)}</td><td class="n"><b>${s3}</b> / ${N} (${pct1(s3 / N)})</td></tr>`;
        }).join("");
    const cols = [["원본 · 필터 없음", SP["원본"]["필터없음"]], ["원본 · 필터 있음", SP["원본"]["필터있음"]], ["정제 · 필터 없음", SP["정제"]["필터없음"]], ["정제 · 필터 있음", SP["정제"]["필터있음"]]];
    byId("tbl-spoil").innerHTML = `<tr><th>가져오는 카드 수</th>${cols.map(c => `<th>${c[0]}</th>`).join("")}</tr>` +
        [["상위 1개 (가장 먼저 보이는 카드)", "k1"], ["상위 2개 (서술 모델에 넘기는 수)", "k2"], ["상위 3개 (검색 기본값)", "k3"]].map(([lab, k]) => `<tr><td>${lab}</td>${cols.map(c => { const v = c[1][k]["스포 질문"]; return `<td class="n"><b>${v}</b> / ${N} (${pct1(v / N)})</td>`; }).join("")}</tr>`).join("");
    const T3 = SP["원본"]["필터있음"].k3["유형별 질문"], ex = SP["원본"]["필터있음_추가"];
    byId("tbl-cat").innerHTML = `<tr><th>원본 · 필터 있음 · 상위 3개 안에 있었던 것</th><th>질문 수</th><th>비율</th></tr>` +
        [["판정·몬스터 카드 (DC, HP, CR, 약점·전술)", "판정·몬스터 카드"], ["비밀 카드 (수도원·그림자의 정체 등)", "비밀 카드"], ["공개 카드에 딸려온 GM 문장 (예: 지혜(통찰) DC 13)", "공개 카드 속 GM 문장"]].map(([lab, k]) => `<tr><td>${lab}</td><td class="n"><b>${T3[k] || 0}</b> / ${N}</td><td class="n">${pct1((T3[k] || 0) / N)}</td></tr>`).join("") +
        `<tr><td>1등으로 보이는 카드가 스포인 질문</td><td class="n"><b>${ex["1등이 스포"]}</b> / ${N}</td><td class="n">${pct1(ex["1등이 스포"] / N)}</td></tr>` +
        `<tr><td>정답 카드보다 위에 스포 카드가 있는 질문</td><td class="n"><b>${ex["정답보다 위에 스포 카드"]}</b> / ${N}</td><td class="n">${pct1(ex["정답보다 위에 스포 카드"] / N)}</td></tr>`;
    const exs = D.leak_examples;
    byId("leak-ex").innerHTML = exs.map(e => `<li>장면 ${e.scene} · "${e.q}" → ${e.rank}번째로 <b>${e.종류}</b> <code>${e.id}</code><br><span style="color:var(--ink2)">${e.내용}…</span></li>`).join("");
})();
