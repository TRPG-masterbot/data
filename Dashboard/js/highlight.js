"use strict";
/* ---------- 개선 수치 강조 (노랑 = 좋아짐, 주황빛 붉은색 = 나빠짐) ---------- */
(function () {
    const arrow = /(\d+(?:\.\d+)?)\s*→\s*(\d+(?:\.\d+)?)/;
    // 1) 큰 숫자 카드: 향상 폭(+), 화살표(→) 카드는 노랑
    document.querySelectorAll(".kpi .big").forEach(b => {
        const t = b.textContent.trim();
        if (/^\+/.test(t) || arrow.test(t))
            b.closest(".kpi").classList.add("imp");
    });
    // 2) 맨 위 한 줄 설명: "75 → 88"의 뒤 숫자
    const rh = document.getElementById("rb-hero");
    if (rh && rh.firstChild)
        (rh.innerHTML = rh.innerHTML.replace(/(\d+(?:\.\d+)?)\s*→\s*(\d+(?:\.\d+)?)/, '$1 → <span class="up">$2</span>'));
    // 3) 룰북 '이후 개선' 표의 정답 근거 열: 늘면 노랑
    document.querySelectorAll("#rb-imp tr").forEach(tr => {
        const td = tr.children[2];
        if (!td)
            return;
        const m = td.textContent.match(arrow);
        if (!m)
            return;
        const a = parseFloat(m[1]), b = parseFloat(m[2]);
        if (b > a)
            td.innerHTML = td.textContent.replace(arrow, '$1 → <span class="up">$2</span>');
    });
    // 4) 룰북 전체 숫자 표: 같은 세트 안에서 정답 근거가 가장 높은 칸
    (function () {
        const rows = [...document.querySelectorAll("#rb-res tr")].slice(1), best = {};
        rows.forEach(tr => { const s = tr.children[1].textContent, v = parseFloat(tr.children[2].textContent); if (!(s in best) || v > best[s])
            best[s] = v; });
        rows.forEach(tr => { const s = tr.children[1].textContent; if (parseFloat(tr.children[2].textContent) === best[s])
            tr.children[2].classList.add("up"); });
    })();
    // 5) 입력 탭 요약표: 변화 열(+면 노랑, -면 붉은색)
    document.querySelectorAll("#in-sum tr").forEach((tr, i) => {
        if (!i)
            return;
        [tr.children[8], tr.children[9]].forEach(td => {
            if (!td)
                return;
            const t = td.textContent.trim();
            if (/^\+/.test(t))
                td.classList.add("up");
            else if (/^-/.test(t))
                td.classList.add("down");
        });
    });
})();
