"""대시보드 만들기: data/ 의 숫자 파일 + src/ 의 화면 조각 -> index.html 한 파일

사용법 (이 폴더에서):
    python build.py

파이썬과 Node.js 가 필요합니다. 화면 코드(src/*.ts)를 TypeScript 에서 JS(js/ 폴더)로 바꾸는 일도 이 스크립트가
알아서 합니다. (처음 한 번은 도구 설치로 1분쯤 걸리고, 이후에는 src/*.ts 를 고쳤을 때만 다시 바꿉니다.)
실행하면 index.html 이 새로 만들어지고, 브라우저로 열어 확인한 뒤 GitHub 에 올리면 됩니다.
(index.html 은 직접 고치지 마세요. 다시 만들 때 덮어써집니다.)
"""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SRC = HERE / "src"
JS = HERE / "js"  # src/*.ts 를 바꾼 결과 (자동으로 만들어지며 GitHub 에는 올리지 않음)
TS_PARTS = ["core", "scenario", "rulebook", "input", "output", "ui", "highlight", "tabs_init"]  # 이어 붙이는 순서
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

# ---------------------------------------------------------------- AI 출력 (data/output.json)
try:
    output = json.loads(read(DATA / "output.json"))
except Exception as e:
    fail(f"data/output.json 을 읽지 못했습니다: {e}")
need = ["headline", "subtitle", "note", "stats", "setup", "results", "chart_results", "examples", "playthrough"]
missing = [k for k in need if k not in output]
if missing:
    fail("data/output.json 에 빠진 항목이 있습니다: " + ", ".join(missing))
# 검산: 그래프에 쓰는 값이 표의 원자료에서 계산한 값과 같은지, 완주 판 수가 맞는지
try:
    S, R = output["setup"], output["results"]
    for i, r in enumerate(R):
        calc = [round(100 * r["direct_correct"] / S["direct_questions"], 1), round(100 * r["within_2s"] / S["total_questions"], 1),
                round(r["total_ms"] / S["total_questions"] / 1000, 2), round(r["output_tokens"] / S["total_questions"], 1)]
        shown = [output["chart_results"]["series"][i]["values"][j] for j in range(4)]
        if abs(calc[0] - shown[0]) > 0.051 or abs(calc[1] - shown[1]) > 0.051 or abs(calc[2] - shown[2]) > 0.0051 or abs(calc[3] - shown[3]) > 0.051:
            fail(f"data/output.json 검산 불일치: '{r['name']}' 표 원자료로 계산하면 {calc} 인데 그래프 값은 {shown} 입니다.")
        if abs(round(r["total_ms"] / S["total_questions"] / 1000, 2) - r["mean_seconds"]) > 0.0051 or abs(round(r["output_tokens"] / S["total_questions"], 1) - r["mean_output_tokens"]) > 0.051:
            fail(f"data/output.json 검산 불일치: '{r['name']}' 의 평균 시간/토큰이 합계÷질문 수와 다릅니다.")
    P = output["playthrough"]
    if sum(x["completed"] for x in P["by_role"]) != P["completed"] or sum(x["runs"] for x in P["by_role"]) != P["runs"]:
        fail("data/output.json 검산 불일치: 직업별 완주·판 수의 합이 전체 값과 다릅니다.")
    if P["completed"] + P["hp_depleted"] + P["blocked"] != P["runs"]:
        fail("data/output.json 검산 불일치: 완주 + 체력 소진 + 막힘 판 수가 전체 판 수와 다릅니다.")
except KeyError as e:
    fail(f"data/output.json 에 필요한 값이 없습니다: {e}")

# ---------------------------------------------------------------- UI · 시험 도구 (data/ui.json, data/devmode.json)
team_need = ["author", "period", "subtitle", "headline", "stats", "case"]
try:
    ui = json.loads(read(DATA / "ui.json"))
    devmode = json.loads(read(DATA / "devmode.json"))
except Exception as e:
    fail(f"data/ui.json 또는 data/devmode.json 을 읽지 못했습니다: {e}")
for name, obj, extra in (("ui.json", ui, ["groups"]), ("devmode.json", devmode, ["stages", "rules"])):
    missing = [k for k in team_need + extra if k not in obj]
    if missing:
        fail(f"data/{name} 에 빠진 항목이 있습니다: " + ", ".join(missing))
    for k in ["title", "symptom", "cause", "fix", "lesson"]:
        if k not in obj["case"]:
            fail(f"data/{name} 의 case 에 '{k}' 가 없습니다.")
# 검산: 플레이 수정 개수가 묶음별 항목 수의 합과 같은지
pf = output.get("play_fixes")
if pf and sum(len(g["items"]) for g in pf["groups"]) != pf["count"]:
    fail(f"data/output.json 검산 불일치: play_fixes.count 는 {pf['count']} 인데 묶음별 항목은 {sum(len(g['items']) for g in pf['groups'])}개입니다.")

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

# ---------------------------------------------------------------- 화면 코드(TS) -> JS (필요할 때만)
ts_files = [SRC / (n + ".ts") for n in TS_PARTS] + [SRC / "types.d.ts", HERE / "tsconfig.json"]
js_files = [JS / (n + ".js") for n in TS_PARTS]
if any(not f.exists() for f in js_files) or max(f.stat().st_mtime for f in ts_files) > min(f.stat().st_mtime for f in js_files):
    npm = shutil.which("npm")
    if not npm:
        fail("Node.js 가 필요합니다. https://nodejs.org 에서 설치한 뒤 다시 실행하세요. (설치 확인: node -v)")
    if not (HERE / "node_modules" / "typescript").exists():
        print("처음 한 번: TypeScript 도구를 설치합니다 (npm install) ...")
        if subprocess.run([npm, "install"], cwd=HERE).returncode != 0:
            fail("npm install 이 실패했습니다. 인터넷 연결을 확인하고 다시 실행하세요.")
    print("화면 코드를 검사하고 변환합니다 (tsc) ...")
    if subprocess.run([npm, "run", "tsc"], cwd=HERE).returncode != 0:
        fail("src/*.ts 에 오류가 있습니다. 위에 나온 파일명:줄번호 를 고친 뒤 다시 실행하세요.")

# ---------------------------------------------------------------- 조립
html = read(SRC / "base.html")


def put(marker, text):
    global html
    if html.count(marker) != 1:
        fail(f"src/base.html 에서 {marker} 표시가 정확히 1개여야 합니다. (지금 {html.count(marker)}개)")
    html = html.replace(marker, text)


put("/*__SCENARIO_DATA__*/null", js_json(scenario))
put("<!--__TAB_SECTIONS__-->", read(SRC / "rulebook_section.html") + "\n" + read(SRC / "input_section.html") + "\n" + read(SRC / "output_section.html") + "\n" + read(SRC / "ui_section.html") + "\n" + read(SRC / "devmode_section.html"))
put("/*__EXTRA_CSS__*/", read(SRC / "style_extra.css") + read(SRC / "theme.css"))
put("/*__EXTRA_JS__*/",
    "/* ---- 룰북 데이터 (data/rulebook.json) ---- */\nconst RB = " + js_json(rulebook) + ";\n"
    "/* ---- 입력 분류 데이터 (data/input.csv 를 집계) ---- */\nconst IN = " + js_json(input_data) + ";\n"
    "/* ---- AI 출력 데이터 (data/output.json) ---- */\nconst OP = " + js_json(output) + ";\n"
    "/* ---- UI · 시험 도구 데이터 (data/ui.json, data/devmode.json) ---- */\nconst UI_D = " + js_json(ui) + ";\nconst DEV_D = " + js_json(devmode) + ";\n\n"
    + "\n".join(read(JS / (n + ".js")) for n in TS_PARTS))

OUT.write_text(html, encoding="utf-8")
print(f"완료: {OUT.name} ({len(html):,}자)  | 입력 분류 최고: {best}, 틀린 문항 {len(wrong)}개")
