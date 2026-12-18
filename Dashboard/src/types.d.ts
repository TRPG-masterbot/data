/* 데이터 모양 설명서 (화면 코드가 data/ 의 값을 어떤 모양으로 기대하는지 적어 둔 곳)
   - 이 파일은 컴파일 결과(js)에 들어가지 않고, 검사에만 쓰입니다.
   - data/rulebook.json 의 키 이름이나 모양이 바뀌면 여기도 같이 고치세요. 안 고치면 `npm run tsc` 가 알려 줍니다. */

/* ---------- 룰북 (data/rulebook.json) ---------- */
interface RbTable { columns: string[]; rows: (string | number)[][]; note: string }
interface RbExperiment { id: string; model: string; change: string; verdict: string; hit1: number; hit3: number; hit5: number; mrr: number; note: string }
/** [이전 값, 이후 값]. 숫자 두 개가 아니면 그냥 글자로 표시 */
type RbPair = [number, number] | string;
interface RbKeyImprovement { change: string; exp: string; correct: RbPair; wrong: RbPair; refuse: RbPair; seconds: RbPair }
interface RbData {
  headline: string; subtitle: string; note: string;
  stats: { value: string; label: string; detail: string }[];
  pipeline: { step: string; desc: string }[];
  setup: { embedding: string; llm_local: string; llm_api: string; vector_db: string; reranker: string };
  results: { columns: string[]; rows: (string | number)[][]; denominator: Record<string, { answerable: number; unanswerable: number }> };
  chart_results: { x: string[]; series: { name: string; values: number[] }[] };
  basic: {
    title: string; note: string;
    final: { correct: number; answerable: number; rate: number; seconds: number; model: string };
    key_improvements: RbKeyImprovement[];
    experiments: RbExperiment[];
  };
  improvements: RbTable; embedding: RbTable; topk: RbTable; rrf: RbTable; errors: RbTable;
  rejected: string[]; lessons: string[];
  links: { readme: string; experiments: string };
}

/* ---------- 입력 분류 (data/input.csv 를 build.py 가 집계한 값) ---------- */
interface InScores {
  accuracy: number; precision: number; recall: number; f1: number;
  mean_ms: number; p95_ms: number; max_ms: number;
  acc_change: number | null; f1_change: number | null;
}
interface InPRF { precision: number; recall: number; f1: number }
interface InWrong { id: string; q: string; d: string; e: string; p: string }
interface InData {
  n: number;
  models: string[];
  summary: Record<string, { old: InScores; new: InScores }>;
  target: Record<string, Record<string, InPRF>>;
  classes: string[];
  diffs: string[];
  by_class: Record<string, Record<string, number>>;
  by_diff: Record<string, Record<string, number>>;
  wrong: InWrong[];
  class_ko: Record<string, string>;
  diff_ko: Record<string, string>;
}

/* ---------- 시나리오 RAG (data/scenario.json) ---------- */
interface ScRow { method: string; filter: boolean; chunks: number; hit1: number; hit3: number; mrr: number }
interface ScSubset { n: number; hit1: number; hit3: number; mrr: number }
interface ScSpoilK { "스포 질문": number; "스포 카드 수": number; "전체 카드 수": number; "유형별 질문": Record<string, number> }
interface ScSpoilCase { k1: ScSpoilK; k2: ScSpoilK; k3: ScSpoilK; "필터있음_추가"?: Record<string, number> }
interface ScenarioData {
  search: ScRow[]; raw: ScRow[];
  subsets: Record<string, Record<string, ScSubset>>;
  leaks: { corpus: string; filter: boolean; gm_in_top3: number; n: number }[];
  miss: number;
  spoil: { n: number } & Record<string, any>;
  leak_examples: { scene: number; q: string; rank: number; id: string; 종류: string; 내용: string }[];
}

/* ---------- AI 출력 (data/output.json) ---------- */
interface OpResult { name: string; direct_correct: number; within_2s: number; total_ms: number; output_tokens: number; mean_seconds: number; mean_output_tokens: number }
interface OutData {
  title: string; author: string; subtitle: string; headline: string; note: string;
  stats: { value: string; label: string; detail: string }[];
  setup: { model: string; quantization: string; device: string; runtime: string; context_length: number; characters: number; chapter: number;
           direct_questions: number; total_questions: number; repeats: number; criterion: string; timing: string; tokens: string };
  results: OpResult[];
  chart_results: { x: string[]; units: string[]; description: string[]; series: { name: string; values: number[] }[] };
  examples: { speaker: string; question: string; reference: string; before: string; after: string }[];
  play_fixes?: PlayFixes;
  playthrough: { version: string; runs: number; completed: number; completion_pct: number; hp_depleted: number; blocked: number;
                 by_role: { role: string; completed: number; runs: number }[]; note: string };
}

/* ---------- 플레이하며 고친 문제 (data/output.json 의 play_fixes) ---------- */
interface PlayFixes {
  title: string; author: string; period: string; summary: string; note: string; count: number;
  highlights: { head: string; before: string; after: string }[];
  groups: { name: string; items: string[] }[];
}

/* ---------- UI · 시험 도구 (data/ui.json, data/devmode.json) ---------- */
interface CaseInfo { title: string; symptom: string; cause: string; fix: string; lesson: string }
interface TeamStat { value: string; label: string; detail: string }
interface UiData {
  author: string; period: string; subtitle: string; headline: string;
  stats: TeamStat[]; groups: { name: string; items: string[] }[]; case: CaseInfo; limits?: string; related?: string;
}
interface DevData {
  author: string; period: string; subtitle: string; headline: string;
  stats: TeamStat[]; stages: { step: string; name: string; items: string[] }[]; rules: string[]; case: CaseInfo;
}

/* ---------- base.html 이 미리 만들어 두는 값 (색·함수는 core.ts 에 있음) ---------- */
declare const D: ScenarioData;
declare const RB: RbData;
declare const IN: InData;
declare const OP: OutData;
declare const UI_D: UiData;
declare const DEV_D: DevData;
