"use strict";
/* ---------- 룰북 RAG 탭 (데이터 RB는 위에서 정의) ---------- */
(function () {
    const R = RB, $ = (id) => document.getElementById(id);
    const esc = (s) => String(s == null ? "–" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    const ea = (s) => esc(s).replace(/"/g, "&quot;");
    const table = (cols, rows, fmt) => `<tr>${cols.map(c => `<th>${esc(c)}</th>`).join("")}</tr>` +
        rows.map(r => `<tr>${r.map((v, i) => `<td class="${typeof v === "number" ? "n" : ""}">${fmt && fmt[i] ? fmt[i](v) : esc(v)}</td>`).join("")}</tr>`).join("");
    const verdict = (v) => `<span class="tag ${v === "채택" ? "ok" : (v === "기각" ? "no" : "")}" style="margin-left:0">${esc(v)}</span>`;
    $("rb-hero").innerHTML = `${esc(R.headline)}<small>${esc(R.subtitle)}</small>`;
    const kc = [TEAL, BRONZE, VIOLET, TEAL];
    $("rb-kpis").innerHTML = R.stats.map((k, i) => `<div class="card kpi"><div class="big" style="color:${kc[i % 4]}">${esc(k.value)}</div><div class="lab">${esc(k.label)}</div><div class="lab" style="color:var(--muted)">${esc(k.detail)}</div></div>`).join("");
    $("rb-note").textContent = R.note;
    // 묶음 막대: 개발셋 / 테스트 × 세 구성
    (function () {
        const C = R.chart_results, cols = [BRONZE, VIOLET, TEAL];
        const W = 980, H = 360, L = 48, Rr = 10, T = 20, Bt = 44, iw = W - L - Rr, ih = H - T - Bt, gw = iw / C.x.length, bw = 64, gap = 8, y = (v) => T + ih - v / 100 * ih;
        let s = `<svg class="ch" viewBox="0 0 ${W} ${H}" role="img" aria-label="구성별 정답 근거 비율">`;
        for (let v = 0; v <= 100; v += 20)
            s += `<line class="${v ? "gl" : "ax"}" x1="${L}" x2="${W - Rr}" y1="${y(v)}" y2="${y(v)}"/><text class="tick" x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${v}%</text>`;
        C.x.forEach((xl, gi) => {
            const cx = L + gw * gi + gw / 2, start = cx - (C.series.length * bw + (C.series.length - 1) * gap) / 2;
            C.series.forEach((se, si) => {
                const v = se.values[gi], x = start + si * (bw + gap), yy = y(v);
                s += `<path d="M${x},${T + ih} V${yy + 5} Q${x},${yy} ${x + 5},${yy} H${x + bw - 5} Q${x + bw},${yy} ${x + bw},${yy + 5} V${T + ih} Z" fill="${cols[si]}"/>`;
                s += `<text class="val" x="${x + bw / 2}" y="${yy - 7}" text-anchor="middle">${v.toFixed(1)}</text>`;
                s += `<rect x="${x - 2}" y="${T}" width="${bw + 4}" height="${ih}" fill="transparent" data-t="${ea(se.name)} · ${ea(xl)}<br><b>${v.toFixed(1)}%</b>"/>`;
            });
            s += `<text class="lab" x="${cx}" y="${T + ih + 26}" text-anchor="middle">${esc(xl)}</text>`;
        });
        s += `</svg>`;
        const el = $("rb-bars");
        el.innerHTML = s;
        bindTips(el);
    })();
    // 파이프라인
    $("rb-pipe").innerHTML = R.pipeline.map((p, i) => `<div class="stp"><b>${i + 1}. ${esc(p.step)}</b>${esc(p.desc)}</div>`).join("");
    const su = R.setup;
    $("rb-setup").textContent = `임베딩: ${su.embedding} · 로컬 LLM: ${su.llm_local} · API LLM: ${su.llm_api} · 벡터DB: ${su.vector_db} · 리랭커: ${su.reranker}`;
    // 구성별 전체 숫자
    $("rb-res").innerHTML = table(R.results.columns, R.results.rows);
    const dn = R.results.denominator;
    $("rb-den").textContent = Object.keys(dn).map(k => `${k}: 답 있음 ${dn[k].answerable} · 답 없음 ${dn[k].unanswerable}`).join("  /  ") + "  (정답 근거는 '답 있음' 질문 중 맞는 규칙을 넘긴 수)";
    // 기본 프로젝트 줄그래프
    const B = R.basic, ex = B.experiments;
    $("rb-line-note").textContent = `${B.title}. ${B.note}. 최종: ${B.final.correct}/${B.final.answerable} (${B.final.rate}%), 질문당 ${B.final.seconds}초 (${B.final.model}).`;
    (function () {
        const W = 980, H = 390, L = 48, Rr = 14, T = 20, Bt = 62, iw = W - L - Rr, ih = H - T - Bt, lo = 60, hi = 135;
        const x = (i) => L + iw * (i / (ex.length - 1)), y = (v) => T + ih - (v - lo) / (hi - lo) * ih, step = iw / (ex.length - 1);
        const ser = [["Hit@1", "hit1", TEAL], ["Hit@3", "hit3", BRONZE], ["Hit@5", "hit5", VIOLET]];
        let s = `<svg class="ch" viewBox="0 0 ${W} ${H}" role="img" aria-label="실험별 Hit 점수">`;
        for (let v = lo; v <= hi; v += 15)
            s += `<line class="${v === lo ? "ax" : "gl"}" x1="${L}" x2="${W - Rr}" y1="${y(v)}" y2="${y(v)}"/><text class="tick" x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
        ser.forEach(([nm, key, col]) => {
            s += `<path d="${ex.map((e, i) => (i ? "L" : "M") + x(i) + "," + y(e[key])).join(" ")}" fill="none" stroke="${col}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>`;
            ex.forEach((e, i) => { s += `<circle class="ring" cx="${x(i)}" cy="${y(e[key])}" r="3.5" fill="${col}"/>`; });
        });
        ex.forEach((e, i) => { s += `<text class="tick" x="${x(i)}" y="${T + ih + 18}" text-anchor="middle" style="font-size:11px">${esc(e.id)}</text>`; });
        // 모델이 바뀌는 구간 표시 (7B → 14B → 9B)
        let a = 0;
        for (let i = 1; i <= ex.length; i++) {
            if (i === ex.length || ex[i].model !== ex[a].model) {
                const x0 = x(a) - step / 2, x1 = x(i - 1) + step / 2;
                s += `<line x1="${x0}" x2="${x1}" y1="${T + ih + 30}" y2="${T + ih + 30}" stroke="var(--axis)" stroke-width="2"/>`;
                s += `<text class="lab" x="${(x0 + x1) / 2}" y="${T + ih + 50}" text-anchor="middle" style="font-size:13px">모델 ${esc(ex[a].model)}</text>`;
                a = i;
            }
        }
        ex.forEach((e, i) => {
            s += `<rect x="${x(i) - step / 2}" y="${T}" width="${step}" height="${ih}" fill="transparent" data-t="실험 ${ea(e.id)} (${ea(e.model)}) · ${ea(e.verdict)}<br>${ea(e.change)}<br>Hit@1 <b>${e.hit1}</b> · Hit@3 <b>${e.hit3}</b> · Hit@5 <b>${e.hit5}</b>${e.note ? "<br>" + ea(e.note) : ""}"/>`;
        });
        s += `</svg>`;
        const el = $("rb-line");
        el.innerHTML = s;
        bindTips(el);
    })();
    // hiGood: true=클수록 좋음(초록 대신 노랑), false=작을수록 좋음, null=방향 없음(색 없음)
    const pair = (a, hiGood) => {
        if (!Array.isArray(a))
            return esc(a);
        const x = a[0], y = a[1];
        const c = (hiGood == null || y === x) ? "" : ((y > x) === hiGood ? "up" : "down");
        return x + " → " + (c ? `<span class="${c}">${y}</span>` : y);
    };
    $("rb-key").innerHTML = table(["바꾼 것", "실험", "정답 근거", "틀린 근거", "거절", "질문당(초)"], B.key_improvements.map(k => [k.change, k.exp, pair(k.correct, true), pair(k.wrong, false), pair(k.refuse, null), pair(k.seconds, false)]), [null, null, v => v, v => v, v => v, v => v]);
    $("rb-exp").innerHTML = table(["실험", "모델", "바꾼 것", "판정", "Hit@1", "Hit@3", "Hit@5", "MRR", "메모"], ex.map(e => [e.id, e.model, e.change, e.verdict, e.hit1, e.hit3, e.hit5, e.mrr, e.note]), [null, null, null, verdict, null, null, null, v => v.toFixed(3), null]);
    // 심화·임베딩·후보 수·RRF·틀린 이유
    $("rb-imp").innerHTML = table(R.improvements.columns, R.improvements.rows, [null, null, null, verdict]);
    $("rb-imp-note").textContent = R.improvements.note;
    $("rb-emb").innerHTML = table(R.embedding.columns, R.embedding.rows);
    $("rb-emb-note").textContent = R.embedding.note;
    $("rb-topk").innerHTML = table(R.topk.columns, R.topk.rows);
    $("rb-topk-note").textContent = R.topk.note;
    $("rb-rrf").innerHTML = table(R.rrf.columns, R.rrf.rows);
    $("rb-rrf-note").textContent = R.rrf.note;
    $("rb-err").innerHTML = table(R.errors.columns, R.errors.rows);
    $("rb-err-note").textContent = R.errors.note;
    $("rb-rej").innerHTML = R.rejected.map(t => `<li>${esc(t)}</li>`).join("");
    $("rb-less").innerHTML = R.lessons.map(t => `<li>${esc(t)}</li>`).join("");
    $("rb-links").innerHTML = `자세한 기록: <a class="lnk" href="${ea(R.links.readme)}" target="_blank" rel="noopener">룰북 README</a> · <a class="lnk" href="${ea(R.links.experiments)}" target="_blank" rel="noopener">실험 기록 전체</a>`;
})();
