# 검색·입력 실험 대시보드

TRPG 마스터봇의 실험 결과(시나리오 RAG, 룰북 RAG, 입력 분류)를 한 화면에서 보는 대시보드입니다.
완성된 `index.html` 파일 하나로 되어 있어서, 내려받아 브라우저(Chrome, Edge)로 열면 바로 보입니다. 보기만 할 때는 설치가 필요 없습니다.
(결과를 고쳐서 `index.html` 을 다시 만들 때는 파이썬과 Node.js 가 필요합니다.)

## 폴더 구조

```
Dashboard/
├─ index.html        완성된 대시보드 (build.py 가 만듦, 직접 고치지 않기)
├─ build.py          data/ 숫자 + src/ 화면 코드를 합쳐 index.html 을 만드는 스크립트 (TS 변환도 알아서 함)
├─ package.json      TypeScript 설치 정보 (npm install 에 사용)
├─ tsconfig.json     TypeScript 검사 설정
├─ README.md         이 문서 (맨 아래 "업로드 기록"에 한 줄씩 적기)
├─ data/             ★ 숫자만 담긴 파일. 보통은 여기만 고치면 됩니다
│   ├─ scenario.json   시나리오 RAG 결과 (질문 120개 실험)
│   ├─ rulebook.json   룰북 RAG 결과
│   ├─ input.csv       입력 분류 결과 (평가 700건 + 요약)
│   ├─ output.json     AI 출력 결과 (대화 응답 속도·정확도, 게임 완주 테스트, 플레이하며 고친 문제)
│   ├─ ui.json         UI(게임 화면) 정리
│   └─ devmode.json    시험 도구(개발자 모드) 정리
└─ src/              화면 모양과 그래프 코드 (화면을 바꿀 때만 만짐)
    ├─ *.ts            그래프·표 코드 (TypeScript). 탭마다 `*_section.html`(화면 뼈대) + `*.ts`(데이터로 채우는 코드) 한 쌍
    ├─ types.d.ts      data/ 파일의 모양 설명 (키 이름을 바꾸면 여기도 고침)
    └─ base.html, *_section.html, *.css   화면 뼈대와 색
```

## 내 결과를 수정해서 올리는 순서

1. 이 저장소를 내려받습니다 (`git pull` 또는 GitHub 에서 `Code > Download ZIP`).
2. 내 파트의 `data/` 파일만 새 결과로 바꿉니다. 다른 파트 파일은 건드리지 않습니다.
3. `Dashboard` 폴더에서 아래를 실행합니다. 파이썬과 Node.js 가 필요합니다. (설치 확인: `python --version`, `node -v`)
   ```
   python build.py
   ```
   - `완료: index.html ...` 이 나오면 성공입니다. 파일 형식이 틀리면 어디가 문제인지 알려 줍니다.
   - **처음 한 번은 1분쯤 걸립니다.** TypeScript 도구를 자동으로 설치하고(`npm install`), 화면 코드를 변환합니다. 두 번째부터는 바로 끝납니다.
   - 화면 코드 변환은 `build.py` 가 알아서 하므로 따로 할 일이 없습니다.
4. `index.html` 을 더블클릭해서 내 탭이 제대로 나오는지 눈으로 확인합니다.
5. 바뀐 `data/` 파일과 `index.html` 을 같이 GitHub 에 올립니다.
6. **이 README 맨 아래 "업로드 기록" 표에 한 줄 적습니다** (날짜, 이름, 파트, 무엇을 바꿨는지).

## 화면 코드(src/*.ts)를 고칠 때

`src/*.ts` 를 고친 뒤 `python build.py` 만 실행하면 됩니다. 실행 때마다 타입 검사를 먼저 하고, 데이터 키 이름 오타나 빠진 값이 있으면 `파일명:줄번호` 와 함께 알려 주며 멈춥니다. 오류를 고친 뒤 다시 실행하세요.

- `data/rulebook.json` 이나 `data/scenario.json` 의 구조(키 이름)를 바꿨다면 `src/types.d.ts` 도 같이 고쳐야 검사가 맞습니다.
- 변환 결과인 `js/` 폴더와 설치되는 `node_modules/` 폴더는 자동으로 만들어지며 GitHub 에 올라가지 않습니다.

## 화면 코드를 TypeScript(TS)로 바꾼 이유와 달라진 점 (2026-12-18)

화면 코드(그래프·표를 그리는 코드)를 JavaScript(JS)에서 TypeScript(TS)로 바꿨습니다. **화면은 바꾸기 전과 똑같습니다.** (세 탭의 화면 구조를 기존 index.html 과 비교해 글자 하나까지 같음을 확인함)

| | 이전 (JS) | 지금 (TS) |
|---|---|---|
| 화면 코드 위치 | `src/*.js` + `src/base.html` 안의 스크립트 | `src/*.ts` (`core`, `scenario`, `rulebook`, `input`, `highlight`, `tabs_init`) |
| 데이터 모양 | 코드를 읽어서 짐작 | `src/types.d.ts` 에 적혀 있음 |
| 키 이름 오타 | 화면을 열어 봐야 알고, 빈칸이나 undefined 로 나옴 | `python build.py` 가 줄 번호와 함께 바로 알려 줌 |
| 만드는 순서 | `python build.py` | 똑같이 `python build.py` (TS 변환은 안에서 자동) |
| 필요한 것 | 파이썬 | 파이썬 + Node.js (처음 한 번 `npm install` 은 `build.py` 가 알아서 함) |
| 새로 생긴 파일 | | `package.json`, `package-lock.json`, `tsconfig.json`, `.gitignore`, `src/types.d.ts` (변환 결과 `js/` 는 만들어지지만 올리지 않음) |

- 이유: 데이터 구조(`rulebook.json` 등)를 코드가 어떻게 읽는지 타입으로 적어 두고, 키 이름 오타와 빠진 값을 실행 전에 잡기 위해서입니다.
- 한계: 값이 틀린 것(예: 79를 97로 적음)은 TS 가 못 잡습니다. 그건 `build.py` 의 검산이 맡습니다.
- 데이터만 고치는 팀원도 지금까지처럼 `data/` 를 고치고 `python build.py` 만 하면 됩니다. 다만 Node.js 가 설치되어 있어야 합니다.

## 파트별 파일과 형식

| 파트 | 고칠 파일 | 형식 |
|---|---|---|
| 시나리오 RAG | `data/scenario.json` | 실험 결과 JSON. 질문 120개 실험 코드(`발표자료/골든셋120_실험/실험코드/make_dash120.py`)가 만드는 값과 같은 형식 |
| 룰북 RAG | `data/rulebook.json` | `headline`, `stats`, `results`, `basic`, `improvements` 등을 가진 JSON. 기존 파일을 열어 같은 키로 값만 바꾸면 됨 |
| AI 출력 | `data/output.json` | `headline`, `stats`, `setup`, `results`, `chart_results`, `examples`, `playthrough`, `play_fixes` 등을 가진 JSON. 정답률·평균 시간이 원자료(정답 수, 총 시간)에서 계산한 값과 같은지, 완주 판 수와 고친 문제 개수가 맞는지 자동 검산함 |
| UI | `data/ui.json` | `headline`, `stats`, `groups`(이식·연출·화면 정리 등), `case`(문제 사례), `limits` 가진 JSON. 사례는 증상·원인·고침·배운 점 4칸 |
| 시험 도구 | `data/devmode.json` | `headline`, `stats`, `stages`(단계별 기능), `rules`, `case` 를 가진 JSON |
| 입력 분류 | `data/input.csv` | 열: `record_type`(model_summary / intent_summary / evaluation), `dataset_version`, `model`, `sample_id`, `query`, `expected`, `difficulty`, `predicted`, `correct`, `latency_ms`, `accuracy_pct` 등. 평가 줄의 정답 수가 요약 줄과 맞는지 자동 검산함 |

## 규칙

- 한글이 깨지지 않게 파일은 UTF-8 로 저장합니다.
- `index.html` 은 `python build.py` 로만 만듭니다. 직접 고치면 다음 빌드 때 사라집니다.
- 같은 파일을 두 사람이 동시에 고치면 충돌합니다. 올리기 전에 `git pull` 로 최신 상태를 받고, 서로 다른 파트의 `data/` 파일을 고치면 충돌이 거의 없습니다. `index.html` 이 충돌하면 `python build.py` 로 다시 만들면 됩니다.
- 화면 색이나 그래프 모양을 바꾸려면 `src/` 를 고칩니다. 이때는 팀에 먼저 알려 주세요.
- 개인 키, 비밀번호는 어떤 파일에도 적지 않습니다.

## 업로드 기록

올릴 때마다 맨 아래에 한 줄을 추가해 주세요. (최신이 아래)

| 날짜 | 작성자 | 파트 | 바꾼 파일 | 내용 |
|---|---|---|---|---|
| 2026-12-18 | woguur-lgtm | 전체 | 전체 | 처음 통합. 시나리오 RAG, 룰북 RAG, 입력 분류 3개 탭으로 구성 (시나리오 120문제 실험, 룰북 성능 데이터, 입력 성능 CSV 반영) |
| 2026-12-18 | woguur-lgtm | 전체(화면 코드) | `src/*.ts`, `build.py`, `package.json`, `tsconfig.json`, `.gitignore`, `README.md` | 화면 코드를 JS 에서 TypeScript 로 변경 (화면 결과는 동일, 위 "달라진 점" 참고). 출력 파트는 아직 받지 못해 포함하지 않음 |
| 2026-12-18 | woguur-lgtm | 전체(빌드 방식) | `build.py`, `.gitignore`, `README.md` | 변환 결과 `js/` 를 GitHub 에서 뺌. `python build.py` 가 TS 변환(npm install 포함)을 자동으로 실행. Node.js 필요 |
| 2026-12-18 | RIbbon-star | AI 출력 · UI · 시험 도구 | `data/output.json`, `data/ui.json`, `data/devmode.json` | `output.json` 끝에 `play_fixes`(플레이하며 고친 서술·진행 문제 22개) 추가, 기존 값은 그대로. UI 탭(`ui.json`, 김재혁 · 민관기)과 시험 도구 탭(`devmode.json`, 개발자 모드) 데이터 새로 추가. 화면 코드는 아직 없음 |
| 2026-12-18 | woguur-lgtm | AI 출력 · UI · 시험 도구 | `src/output.ts`, `src/ui.ts`, `src/output_section.html`, `src/ui_section.html`, `src/devmode_section.html`, `src/core.ts`, `src/types.d.ts`, `src/base.html`, `src/tabs_init.ts`, `build.py`, `data/ui.json`, `README.md` | 올라온 `output.json`·`ui.json`·`devmode.json` 으로 탭 3개(AI 출력, UI, 시험 도구) 화면 추가. `src/` 파일 12개 → 17개(탭마다 `*_section.html` + `*.ts` 한 쌍). `build.py` 에 출력 값 검산 추가. `ui.json` 보완: 이식 순서 Gradio → 웹 → React, 선택지 키 1~9 다음 a~z, 화폐는 화면 표시만 gp, 그림 71장·결말 슬라이드·체력바·도움말·저장 항목과 확인하지 못한 것 추가 |
|  |  |  |  |  |
