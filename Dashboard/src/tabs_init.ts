/* 주소 끝이 #rulebook, #input, #output, #ui, #devmode 이면 그 탭을 먼저 연다 */
(function(){ const h=location.hash.slice(1); if(h==="rulebook"||h==="input"||h==="output"||h==="ui"||h==="devmode") goTab(h); })();
