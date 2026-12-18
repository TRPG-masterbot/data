"use strict";
/* ---------- 입력(의도 분류) 탭 (데이터 IN은 위에서 정의) ---------- */
(function () {
    const $ = (id) => document.getElementById(id);
    const esc = (s) => String(s == null ? "–" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    const ea = (s) => esc(s).replace(/"/g, "&quot;");
    const M = IN.models, S = IN.summary, KO = IN.class_ko, DK = IN.diff_ko;
    const best = [...M].sort((a, b) => S[b].new.accuracy - S[a].new.accuracy)[0];
    const base = M[0];
    const nw = (m) => S[m].new, ol = (m) => S[m].old;
    const f1 = (v) => v.toFixed(1);
    const ms = (v) => v < 1 ? v.toFixed(2) : v.toFixed(1);
    $("in-hero").innerHTML = `입력 분류 정확도가 ${esc(base)} ${f1(nw(base).accuracy)}% → ${esc(best)} <span class="up">${f1(nw(best).accuracy)}%</span>로 올랐습니다.<small>새 평가셋 ${IN.n}문항 · 문장 종류 5가지 · 방식 ${M.length}개 비교</small>`;
    const fastest = [...M].sort((a, b) => nw(a).mean_ms - nw(b).mean_ms)[0];
    const kp = [[f1(nw(best).accuracy) + "%", "가장 정확한 방식: " + best, TEAL],
        ["+" + f1(nw(best).accuracy - nw(base).accuracy) + "%p", esc(base) + " → " + esc(best) + " 향상 폭", VIOLET],
        [f1(nw(best).f1) + "%", "F1 점수 (" + best + ")", BRONZE],
        [ms(nw(best).mean_ms) + "ms", "질문당 평균 시간 (" + best + ")", TEAL]];
    $("in-kpis").innerHTML = kp.map(k => `<div class="card kpi"><div class="big" style="color:${k[2]}">${k[0]}</div><div class="lab">${k[1]}</div></div>`).join("");
    // 막대: 이전 / 새
    (function () {
        const W = 980, H = 400, L = 48, Rr = 10, T = 20, Bt = 64, iw = W - L - Rr, ih = H - T - Bt, gw = iw / M.length, bw = 34, gap = 3, y = (v) => T + ih - v / 100 * ih;
        let s = `<svg class="ch" viewBox="0 0 ${W} ${H}" role="img" aria-label="방식별 정확도">`;
        for (let v = 0; v <= 100; v += 20)
            s += `<line class="${v ? "gl" : "ax"}" x1="${L}" x2="${W - Rr}" y1="${y(v)}" y2="${y(v)}"/><text class="tick" x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${v}%</text>`;
        M.forEach((m, i) => {
            const cx = L + gw * i + gw / 2;
            [[ol(m), BRONZE, -1, "이전 평가셋"], [nw(m), TEAL, 1, "새 평가셋"]].forEach(([r, col, d, lab]) => {
                const v = r.accuracy, x = cx + (d < 0 ? -bw - gap / 2 : gap / 2), yy = y(v);
                s += `<path d="M${x},${T + ih} V${yy + 5} Q${x},${yy} ${x + 5},${yy} H${x + bw - 5} Q${x + bw},${yy} ${x + bw},${yy + 5} V${T + ih} Z" fill="${col}"/>`;
                s += `<text class="val" x="${x + bw / 2}" y="${yy - 7}" text-anchor="middle" style="font-size:12px">${Math.round(v)}</text>`;
                s += `<rect x="${x - 2}" y="${T}" width="${bw + 4}" height="${ih}" fill="transparent" data-t="${ea(m)} · ${lab}<br>정확도 <b>${f1(v)}%</b>"/>`;
            });
            const words = m.split(" + ").length > 1 ? m.split(" + ") : m.split(" ");
            words.forEach((w, k) => s += `<text class="lab" x="${cx}" y="${T + ih + 22 + k * 16}" text-anchor="middle" style="font-size:12px;${m === best ? "font-weight:700" : ""}">${esc(w)}</text>`);
        });
        s += `</svg>`;
        const el = $("in-bars");
        el.innerHTML = s;
        bindTips(el);
    })();
    // 전체 숫자 (좋은 값 강조)
    (function () {
        const cols = [["정확도", "accuracy", 1], ["정밀도", "precision", 1], ["재현율", "recall", 1], ["F1", "f1", 1], ["평균(ms)", "mean_ms", -1], ["p95(ms)", "p95_ms", -1], ["최대(ms)", "max_ms", -1]];
        const bestv = {};
        cols.forEach(([, k, dir]) => { const vs = M.map(m => nw(m)[k]); bestv[k] = dir > 0 ? Math.max(...vs) : Math.min(...vs); });
        let h = `<tr><th>방식</th>${cols.map(c => `<th>${c[0]}</th>`).join("")}<th>정확도 변화</th><th>F1 변화</th></tr>`;
        M.forEach(m => {
            const r = nw(m);
            h += `<tr class="${m === best ? "cardrow" : ""}"><td>${esc(m)}</td>` + cols.map(([, k]) => `<td class="n ${Math.abs(r[k] - bestv[k]) < 1e-9 ? "best" : ""}">${k.endsWith("_ms") ? ms(r[k]) : f1(r[k])}</td>`).join("") +
                `<td class="n">${r.acc_change == null ? "–" : (r.acc_change > 0 ? "+" : "") + r.acc_change.toFixed(1)}</td><td class="n">${r.f1_change == null ? "–" : (r.f1_change > 0 ? "+" : "") + r.f1_change.toFixed(1)}</td></tr>`;
        });
        $("in-sum").innerHTML = h;
    })();
    // 히트맵식 표
    function heat(id, keys, labels, data) {
        const col = (v) => `background:rgba(43,163,168,${(0.08 + 0.5 * v / 100).toFixed(2)})`;
        let h = `<tr><th>방식</th>${keys.map((k) => `<th>${esc(labels[k] || k)}</th>`).join("")}</tr>`;
        M.forEach(m => { h += `<tr class="${m === best ? "cardrow" : ""}"><td>${esc(m)}</td>` + keys.map((k) => { const v = data[m][k]; return `<td class="n" style="${col(v)}">${Math.round(v)}</td>`; }).join("") + `</tr>`; });
        $(id).innerHTML = h;
    }
    heat("in-cls", IN.classes, KO, IN.by_class);
    heat("in-dif", IN.diffs, DK, IN.by_diff);
    // 룰/시나리오 목표 의도
    (function () {
        let h = `<tr><th rowspan="2">방식</th><th colspan="3">룰 질문</th><th colspan="3">시나리오 질문</th></tr><tr><th>정밀도</th><th>재현율</th><th>F1</th><th>정밀도</th><th>재현율</th><th>F1</th></tr>`;
        M.forEach(m => {
            const t = IN.target[m];
            h += `<tr class="${m === best ? "cardrow" : ""}"><td>${esc(m)}</td>` + ["rule_question", "scenario_question"].map(c => ["precision", "recall", "f1"].map(k => `<td class="n">${f1(t[c][k])}</td>`).join("")).join("") + `</tr>`;
        });
        $("in-tgt").innerHTML = h;
    })();
    // 틀린 문장
    const W = IN.wrong;
    $("in-wrong-h").textContent = `${best}가 틀린 ${W.length}문항`;
    $("in-wrong").innerHTML = `<tr><th>번호</th><th>문장</th><th>난이도</th><th>정답 종류</th><th>예측한 종류</th></tr>` +
        W.map(w => `<tr><td>${esc(w.id)}</td><td>${esc(w.q)}</td><td>${esc(DK[w.d] || w.d)}</td><td>${esc(KO[w.e] || w.e)}</td><td>${esc(KO[w.p] || w.p)}</td></tr>`).join("");
    // 알게 된 것 (데이터에서 계산)
    const worstCls = [...IN.classes].sort((a, b) => IN.by_class[best][a] - IN.by_class[best][b])[0];
    const bestCls = [...IN.classes].sort((a, b) => IN.by_class[best][b] - IN.by_class[best][a])[0];
    const hard = IN.by_diff[best].Hard, easy = IN.by_diff[best].Easy;
    const drops = M.filter(m => (nw(m).acc_change ?? 0) < 0).length;
    const top2 = [...M].sort((a, b) => nw(b).accuracy - nw(a).accuracy).slice(0, 2);
    const lat = [...M].sort((a, b) => nw(a).mean_ms - nw(b).mean_ms);
    $("in-take").innerHTML = [
        `<b>${esc(best)}가 가장 정확합니다.</b> 정확도 ${f1(nw(best).accuracy)}%로 ${esc(top2[1])}(${f1(nw(top2[1]).accuracy)}%)보다 ${f1(nw(best).accuracy - nw(top2[1]).accuracy)}%p 높고, 단순 규칙 방식(${esc(base)})은 ${f1(nw(base).accuracy)}%에 그쳤습니다.`,
        `<b>쉬운 문장보다 어려운 문장에서 점수가 낮습니다.</b> ${esc(best)} 기준 쉬움 ${Math.round(easy)}% · 어려움 ${Math.round(hard)}%입니다.`,
        `<b>종류별로 차이가 있습니다.</b> ${esc(best)}는 ${esc(KO[bestCls])}(${Math.round(IN.by_class[best][bestCls])}%)을 가장 잘 맞히고, ${esc(KO[worstCls])}(${Math.round(IN.by_class[best][worstCls])}%)에서 가장 많이 틀립니다.`,
        `<b>새 평가셋에서는 이전보다 점수가 내려간 방식이 많습니다.</b> ${drops === M.length ? "모든 방식" : M.length + "개 중 " + drops + "개"}의 정확도가 내려갔습니다. 평가셋이 달라지면 점수도 달라지므로, 새 질문으로 다시 재는 것이 의미 있습니다.`,
        `<b>정확도와 속도는 맞바꾸는 면이 있습니다.</b> 가장 빠른 ${esc(lat[0])}(${ms(nw(lat[0]).mean_ms)}ms)는 정확도가 ${f1(nw(lat[0]).accuracy)}%이고, ${esc(best)}는 ${ms(nw(best).mean_ms)}ms로 느리지만 정확합니다. 다만 분류 한 번의 평균 시간은 모든 방식이 ${ms(Math.max(...M.map(m => nw(m).mean_ms)))}ms 이하입니다.`
    ].map(t => `<li>${t}</li>`).join("");
})();
