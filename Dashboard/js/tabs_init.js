"use strict";
/* 주소 끝이 #rulebook 또는 #input 이면 그 탭을 먼저 연다 */
(function () { const h = location.hash.slice(1); if (h === "rulebook" || h === "input")
    goTab(h); })();
