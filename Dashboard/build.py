"""대시보드 만들기: data/ 의 숫자 파일 + src/ 의 화면 조각 -> index.html 한 파일

사용법 (이 폴더에서):
    python build.py

데이터(data/)만 고칠 때는 파이썬만 있으면 됩니다. 화면 코드(src/*.ts)를 고쳤다면 먼저 `npm run tsc` (Node.js 필요). 실행하면 index.html 이 새로 만들어지고,
브라우저로 열어 확인한 뒤 GitHub 에 올리면 됩니다. (index.html 은 직접 고치지 마세요. 다시 만들 때 덮어써집니다.)
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SRC = HERE / "src"
JS = HERE / "js"  # src/*.ts 를 `npm run tsc` 로 바꾼 결과 (화면 코드)
TS_PARTS = ["core", "scenario", "rulebook", "input", "highlight", "tabs_init"]  # 이어 붙이는 순서
OUT = HERE / "index.html"


def read(p):
    return p.read_text(encoding="utf-8-sig")


def js_json(obj):
    # </script> 로 읽히지 않게 "</" 를 막는다
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def fail(msg):
    sys.exit("\n[만들기 실패] " + msg + "\n")


# ---------------------------------------------------------------- 시나리오 RAG (data/scenario.json)
try:
    scenario = json.loads(read(DATA / "scenario.json"))
except Exception as e:
    fail(f"data/scenario.json 을 읽지 못했습니다: {e}")

# ---------------------------------------------------------------- 룰북 RAG (data/rulebook.json)
try:
    rulebook = json.loads(read(DATA / "rulebook.json"))
except Exception as e:
    fail(f"data/rulebook.json 을 읽지 못했습니다: {e}")
need = ["headline", "subtitle", "note", "stats", "pipeline", "setup", "results", "chart_results", "basic",
        "improvements", "embedding", "topk", "rrf", "errors", "rejected", "lessons", "links"]
missing = [k for k in need if k not in rulebook]
if missing:
    fail("data/rulebook.json 에 빠진 항목이 있습니다: " + ", ".join(missing))

# ---------------------------------------------------------------- 입력 분류 (data/input.csv 를 집계)
try:
    rows = list(csv.DictReader((DATA / "input.csv").open(encoding="utf-8-sig", newline="")))
except Exception as e:
    fail(f"data/input.csv 를 읽지 못했습니다: {e}")


def fl(s):
    return float(s) if s not in ("", None) else None


models = []
for r in rows:
    if r["record_type"] == "model_summary" and r["model"] not in models:
        models.append(r["model"])
if not models:
    fail("data/input.csv 에 model_summary 줄이 없습니다. (열 이름: record_type, model, ...)")

summary = {m: {} for m in models}
target = {m: {} for m in models}
ev = [r for r in rows if r["record_type"] == "evaluation"]
for r in rows:
    if r["record_type"] == "model_summary":
        summary[r["model"]][r["dataset_version"]] = dict(
            accuracy=fl(r["accuracy_pct"]), precision=fl(r["precision_pct"]), recall=fl(r["recall_pct"]), f1=fl(r["f1_pct"]),
            mean_ms=fl(r["mean_latency_ms"]), p95_ms=fl(r["p95_latency_ms"]), max_ms=fl(r["max_latency_ms"]),
            acc_change=fl(r["accuracy_change_pp"]), f1_change=fl(r["f1_change_pp"]))
    elif r["record_type"] == "intent_summary":
        target[r["model"]][r["intent"]] = dict(precision=fl(r["precision_pct"]), recall=fl(r["recall_pct"]), f1=fl(r["f1_pct"]))

classes = ["rule_question", "scenario_question", "combat_action", "world_action", "mixed_action"]
diffs = ["Easy", "Normal", "Hard"]


def rate(sub):
    return 100.0 * sum(int(x["correct"]) for x in sub) / len(sub) if sub else 0


by_class = {m: {c: rate([x for x in ev if x["model"] == m and x["expected"] == c]) for c in classes} for m in models}
by_diff = {m: {d: rate([x for x in ev if x["model"] == m and x["difficulty"] == d]) for d in diffs} for m in models}
best = max(models, key=lambda m: summary[m]["new"]["accuracy"])
wrong = [dict(id=x["sample_id"], q=x["query"], d=x["difficulty"], e=x["expected"], p=x["predicted"])
         for x in ev if x["model"] == best and x["correct"] == "0"]

# 검산: 평가 줄에서 직접 센 정확도가 요약 줄의 값과 같은지 (CSV 를 잘못 붙였을 때 바로 알려 줌)
for m in models:
    calc = rate([x for x in ev if x["model"] == m])
    if abs(calc - summary[m]["new"]["accuracy"]) >= 0.01:
        fail(f"data/input.csv 검산 불일치: {m} 요약 정확도 {summary[m]['new']['accuracy']:.1f}% 인데 평가 줄로 세면 {calc:.1f}% 입니다.")

input_data = dict(
    n=len({x["sample_id"] for x in ev}), models=models, summary=summary, target=target, classes=classes, diffs=diffs,
    by_class=by_class, by_diff=by_diff, wrong=wrong,
    class_ko={"rule_question": "룰 질문", "scenario_question": "시나리오 질문", "combat_action": "전투 행동",
              "world_action": "세계 행동", "mixed_action": "혼합 행동"},
    diff_ko={"Easy": "쉬움", "Normal": "보통", "Hard": "어려움"})

# ---------------------------------------------------------------- 화면 코드(TS) 가 최신인지 확인
for n in TS_PARTS:
    ts, js = SRC / (n + ".ts"), JS / (n + ".js")
    if not js.exists() or js.stat().st_mtime < ts.stat().st_mtime - 5:  # 5초 여유: 내려받을 때 파일 시각이 조금씩 다를 수 있음
        fail(f"src/{n}.ts 를 고친 뒤 아직 변환하지 않았습니다. 먼저 `npm run tsc` 를 실행하세요. (오류가 나면 그 내용을 고치면 됩니다)")

# ---------------------------------------------------------------- 조립
html = read(SRC / "base.html")


def put(marker, text):
    global html
    if html.count(marker) != 1:
        fail(f"src/base.html 에서 {marker} 표시가 정확히 1개여야 합니다. (지금 {html.count(marker)}개)")
    html = html.replace(marker, text)


put("/*__SCENARIO_DATA__*/null", js_json(scenario))
put("<!--__TAB_SECTIONS__-->", read(SRC / "rulebook_section.html") + "\n" + read(SRC / "input_section.html"))
put("/*__EXTRA_CSS__*/", read(SRC / "style_extra.css") + read(SRC / "theme.css"))
put("/*__EXTRA_JS__*/",
    "/* ---- 룰북 데이터 (data/rulebook.json) ---- */\nconst RB = " + js_json(rulebook) + ";\n"
    "/* ---- 입력 분류 데이터 (data/input.csv 를 집계) ---- */\nconst IN = " + js_json(input_data) + ";\n\n"
    + "\n".join(read(JS / (n + ".js")) for n in TS_PARTS))

OUT.write_text(html, encoding="utf-8")
print(f"완료: {OUT.name} ({len(html):,}자)  | 입력 분류 최고: {best}, 틀린 문항 {len(wrong)}개")
