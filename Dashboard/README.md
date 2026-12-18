# 검색·입력 실험 대시보드

TRPG 마스터봇의 실험 결과(시나리오 RAG, 룰북 RAG, 입력 분류)를 한 화면에서 보는 대시보드입니다.
`index.html` 파일 하나로 되어 있어서, 내려받아 브라우저(Chrome, Edge)로 열면 바로 보입니다. 서버나 설치는 필요 없습니다.

## 폴더 구조

```
Dashboard/
├─ index.html        완성된 대시보드 (build.py 가 만듦, 직접 고치지 않기)
├─ build.py          data/ 숫자 + js/ 화면 코드를 합쳐 index.html 을 만드는 스크립트
├─ package.json      TypeScript 설치 정보 (npm install 에 사용)
├─ tsconfig.json     TypeScript 검사 설정
├─ js/               src/*.ts 를 변환한 결과 (npm run tsc 가 만듦, 직접 고치지 않기, 같이 올리기)
├─ README.md         이 문서 (맨 아래 "업로드 기록"에 한 줄씩 적기)
├─ data/             ★ 숫자만 담긴 파일. 보통은 여기만 고치면 됩니다
│   ├─ scenario.json   시나리오 RAG 결과 (질문 120개 실험)
│   ├─ rulebook.json   룰북 RAG 결과
│   └─ input.csv       입력 분류 결과 (평가 700건 + 요약)
└─ src/              화면 모양과 그래프 코드 (화면을 바꿀 때만 만짐)
    ├─ *.ts            그래프·표 코드 (TypeScript)
    ├─ types.d.ts      data/ 파일의 모양 설명 (키 이름을 바꾸면 여기도 고침)
    └─ base.html, *_section.html, *.css   화면 뼈대와 색
```

## 내 결과를 수정해서 올리는 순서

1. 이 저장소를 내려받습니다 (`git pull` 또는 GitHub 에서 `Code > Download ZIP`).
2. 내 파트의 `data/` 파일만 새 결과로 바꿉니다. 다른 파트 파일은 건드리지 않습니다.
3. `Dashboard` 폴더에서 아래를 실행합니다. 파이썬만 있으면 됩니다.
   ```
   python build.py
   ```
   - `완료: index.html ...` 이 나오면 성공입니다. 파일 형식이 틀리면 어디가 문제인지 알려 줍니다.
   - `data/` 만 고쳤다면 Node.js 는 필요 없습니다.
4. `index.html` 을 더블클릭해서 내 탭이 제대로 나오는지 눈으로 확인합니다.
5. 바뀐 `data/` 파일과 `index.html` 을 같이 GitHub 에 올립니다.
6. **이 README 맨 아래 "업로드 기록" 표에 한 줄 적습니다** (날짜, 이름, 파트, 무엇을 바꿨는지).

## 화면 코드(src/*.ts)를 고칠 때

처음 한 번만 `npm install` (Node.js 필요). 그다음 고칠 때마다:
```
npm run tsc
python build.py
```
- `npm run tsc` 는 타입 검사를 겸합니다. 데이터 키 이름 오타나 빠진 값이 있으면 여기서 줄 번호와 함께 알려 줍니다.
- 에러가 있으면 `js/` 가 갱신되지 않고, `build.py` 가 "먼저 npm run tsc 를 실행하세요"라고 멈춥니다.
- `data/rulebook.json` 이나 `data/scenario.json` 의 구조를 바꿨다면 `src/types.d.ts` 도 같이 고쳐야 검사가 맞습니다.

## 화면 코드를 TypeScript(TS)로 바꾼 이유와 달라진 점 (2026-12-18)

화면 코드(그래프·표를 그리는 코드)를 JavaScript(JS)에서 TypeScript(TS)로 바꿨습니다. **화면은 바꾸기 전과 똑같습니다.** (세 탭의 화면 구조를 기존 index.html 과 비교해 글자 하나까지 같음을 확인함)

| | 이전 (JS) | 지금 (TS) |
|---|---|---|
| 화면 코드 위치 | `src/*.js` + `src/base.html` 안의 스크립트 | `src/*.ts` (`core`, `scenario`, `rulebook`, `input`, `highlight`, `tabs_init`) |
| 데이터 모양 | 코드를 읽어서 짐작 | `src/types.d.ts` 에 적혀 있음 |
| 키 이름 오타 | 화면을 열어 봐야 알고, 빈칸이나 undefined 로 나옴 | `npm run tsc` 가 줄 번호와 함께 바로 알려 줌 |
| 만드는 순서 | `python build.py` | (TS 를 고쳤을 때만) `npm run tsc` → `python build.py` |
| 필요한 것 | 파이썬 | 데이터만 고칠 때는 파이썬만. TS 를 고칠 때는 Node.js 도 |
| 새로 생긴 파일 | | `package.json`, `tsconfig.json`, `js/` (TS 를 변환한 결과) |

- 이유: 데이터 구조(`rulebook.json` 등)를 코드가 어떻게 읽는지 타입으로 적어 두고, 키 이름 오타와 빠진 값을 실행 전에 잡기 위해서입니다.
- 한계: 값이 틀린 것(예: 79를 97로 적음)은 TS 가 못 잡습니다. 그건 `build.py` 의 검산이 맡습니다.
- 데이터만 고치는 팀원은 지금까지처럼 `data/` 를 고치고 `python build.py` 만 하면 됩니다. `js/` 를 같이 올려 두었기 때문에 Node.js 를 설치하지 않아도 됩니다.

## 파트별 파일과 형식

| 파트 | 고칠 파일 | 형식 |
|---|---|---|
| 시나리오 RAG | `data/scenario.json` | 실험 결과 JSON. 질문 120개 실험 코드(`발표자료/골든셋120_실험/실험코드/make_dash120.py`)가 만드는 값과 같은 형식 |
| 룰북 RAG | `data/rulebook.json` | `headline`, `stats`, `results`, `basic`, `improvements` 등을 가진 JSON. 기존 파일을 열어 같은 키로 값만 바꾸면 됨 |
| 입력 분류 | `data/input.csv` | 열: `record_type`(model_summary / intent_summary / evaluation), `dataset_version`, `model`, `sample_id`, `query`, `expected`, `difficulty`, `predicted`, `correct`, `latency_ms`, `accuracy_pct` 등. 평가 줄의 정답 수가 요약 줄과 맞는지 자동 검산함 |

## 규칙

- 한글이 깨지지 않게 파일은 UTF-8 로 저장합니다.
- `index.html` 은 `python build.py` 로만, `js/` 는 `npm run tsc` 로만 만듭니다. 직접 고치면 다음 빌드 때 사라집니다.
- 같은 파일을 두 사람이 동시에 고치면 충돌합니다. 올리기 전에 `git pull` 로 최신 상태를 받고, 서로 다른 파트의 `data/` 파일을 고치면 충돌이 거의 없습니다. `index.html` 이나 `js/` 가 충돌하면 `npm run tsc`, `python build.py` 로 다시 만들면 됩니다.
- 화면 색이나 그래프 모양을 바꾸려면 `src/` 를 고칩니다. 이때는 팀에 먼저 알려 주세요.
- 개인 키, 비밀번호는 어떤 파일에도 적지 않습니다.

## 업로드 기록

올릴 때마다 맨 아래에 한 줄을 추가해 주세요. (최신이 아래)

| 날짜 | 작성자 | 파트 | 바꾼 파일 | 내용 |
|---|---|---|---|---|
| 2026-12-18 | woguur-lgtm | 전체 | 전체 | 처음 통합. 시나리오 RAG, 룰북 RAG, 입력 분류 3개 탭으로 구성 (시나리오 120문제 실험, 룰북 성능 데이터, 입력 성능 CSV 반영) |
| 2026-12-18 | woguur-lgtm | 전체(화면 코드) | `src/*.ts`, `js/`, `build.py`, `package.json`, `tsconfig.json`, `README.md` | 화면 코드를 JS 에서 TypeScript 로 변경 (화면 결과는 동일, 위 "달라진 점" 참고). 출력 파트는 아직 받지 못해 포함하지 않음 |
|  |  |  |  |  |
