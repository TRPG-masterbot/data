<h1 align="center">
  TRPG 마스터봇
</h1>

<p align="center"><b>
  D&amp;D 5e 룰북과 시나리오를 근거로 게임을 진행하는 AI 게임 마스터
</b>
  <br>
  <b>KT CLOUD Generative AI BASIC PROJECT / Team 5 DICE</b>
</p>

<h2>
  통합 코드 파일
</h2>

<p>
  <code>TRPG_masterbot_v1_4.ipynb</code>
</p>

<h2>
  프로젝트 소개
</h2>

<p>
  개발 목적<br>
  - 생성형 AI의 핵심적인 기능인 RAG, 데이터 정제, LLM 출력을 게임과 융합한 한국어 기반 TRPG 챗봇 개발<br><br>
  해결하려는 문제<br>
  - 한국어 규칙 문서 부족<br>
  - 규칙의 일관성<br>
  - 비밀 요소 누설 방지<br>
  - 입력과 자연스러운 생성 메시지
</p>

<h2>
  주요 기능
</h2>

| 기능 | 설명 |
|---|---|
| 게임 엔진 | 주사위 굴림 판정 시스템, 1인 턴제 전투, HP·상태·직업,자원 표시, 체크포인트 |
| 정보 공개 | 카드 166장 중 장면·직업·단서·방문한 방 조건을 충족한 카드만 공개 |
| 룰북 RAG | 상황에 맞는 SRD 규칙 근거 검색 |
| 시나리오 RAG | 카드 1장을 청크 1개로 구성, GM 전용 글 제외, 상태 필터 검색으로 현재 볼 수 있는 카드 제공 |
| 입력 데이터 정제 | 입력 문장을 키워드로 분류, 처리 시간 단축을 위한 검색 결과 JSON 파일 생성 |
| AI 서술 | 검색된 카드와 판정 결과를 근거로 LLM(Qwen)이 장면 서술 |
| 웹 화면 | 브라우저 UI, SVG 그림, Web Audio 합성 효과음, 전투 시험장 |

<h2>
  시스템 아키텍처
</h2>

<p align="center">
  <img src="./Image/System%20Architecture.png" width="800">
</p>

<h2>
  기술 스택
</h2>

| 구분 | 사용 기술 |
|---|---|
| 언어 | Python 3.10+, JavaScript |
| 게임 엔진 | dataclasses, JSON 데이터 기반 설계, 시드 고정 난수 |
| 웹 | http.server(표준 라이브러리), HTML · CSS · JavaScript, SVG, Web Audio API |
| RAG | sentence-transformers (intfloat/multilingual-e5-small), numpy 코사인 유사도, ChromaDB(실험 노트북) |
| LLM | Ollama, Qwen3.5:9B |
| 평가 | 골든셋 120문항, Hit@k · MRR, GM 정보 노출 수 |
| 테스트 | unittest |
| 환경·배포 | Google Colab, Render |

<h2>
  프로젝트 구조
</h2>

<table>
  <tr><th>파트</th><th>담당</th><th>내용</th><th>폴더</th></tr>
  <tr><td>룰북 RAG</td><td>민관기</td><td>룰 질문 → 검증된 룰북 근거</td><td><code>Min</code></td></tr>
  <tr><td>시나리오 RAG</td><td>김재혁</td><td>지금 볼 수 있는 시나리오 카드 검색</td><td><code>Kim</code></td></tr>
  <tr><td>입력</td><td>장우창</td><td>입력 분류 · 두 RAG 통합 검색</td><td><code>Jang</code></td></tr>
  <tr><td>출력</td><td>배준호</td><td>대사·장면 생성 · 게임 화면</td><td><code>Bae</code></td></tr>
</table>
<p>
  폴더 내부의 파일은 각 폴더의 README.md 파일에 설염이 작성되어 있습니다.
</p>

<h2>
  실행 방법
</h2>

**요구 사항:** Python 3.10 이상 (게임 엔진은 표준 라이브러리만 사용)

```bash
# 1) 웹 게임 실행
python -m server.webapp          # http://127.0.0.1:8000

# 2) 시나리오 RAG 사용 시 라이브러리 설치
pip install -r requirements.txt

# 3) AI 서술 사용 시 (Ollama 별도 실행 필요)
python -m server.webapp --narrator ollama --model <모델명>
```

- 터미널 실행: `python -m game.cli`
- 테스트 실행: `python -m unittest discover -s tests -t .`
- Colab 실행: `colab/README.md` 참고
- 배포 URL: https://ergonomic-gosling-finishing.ngrok-free.dev
  -> 서버(Colab)를 실행할 때만 작동 / 주소 무작위 변경

<h2>
  사용 방법
</h2>

### 플레이어

1. **게임 시작**  
   캐릭터를 선택하고 새 여정을 시작합니다.

2. **대화와 행동 입력**  
   입력창에 대사를 작성하고 `Enter` 또는 전송 버튼으로 보냅니다. 행동은 화면의 행동 아이콘을 사용하거나 `**행동 내용**` 형식으로 입력합니다. 표시된 행동 버튼과 추천 문장도 활용할 수 있습니다.

3. **게임 정보 확인**  
   ‘퀘스트’에서 의뢰와 목표를, ‘현재 상태’에서 체력·소지금·장비·소지품을 확인합니다. ‘지도’에서는 이동 가능한 장소를 확인하고 이동 버튼을 선택합니다.

4. **판정과 전투 진행**  
   판정이나 전투가 발생하면 화면에 표시된 행동을 선택하고, 안내에 따라 주사위를 굴려 진행합니다.

### 개발자

1. **개발자 모드 활성화**  
   ‘개발자 도구’를 펼치고 ‘개발자 모드 켜기’를 선택합니다.

2. **테스트 상황 준비**  
   전용 도구로 특정 장소로 이동하거나 인물을 만나고, 전투를 시작해 필요한 상황을 재현합니다. 판정 성공·실패 지정과 체력 회복 기능도 사용할 수 있습니다.

3. **이전 기록 복구**  
   선택을 바꿔 시험하거나 사망 이전으로 돌아가려면 ‘기록 새로고침’을 누르고, 되돌릴 기록을 선택한 뒤 ‘선택한 기록 복구’를 실행합니다.

4. **응답과 오류 확인**  
   ‘대화·처리 진단’에서 입력·응답·처리 시간·오류를 확인합니다. ‘대화 복사’와 ‘전체 진단 복사’로 기록을 내보내 재현 및 분석에 활용합니다.

개발자 도구로 변경한 상태와 판정 결과는 테스트 기록에 남으며, 일반 플레이 결과와 구분합니다.

<h2>
  테스트 결과 및 평가 지표
</h2>

<p align="center">
  <img src="./Image/Rule_RAG_Comparision.png" width="600">
</p>

<p align="center">
  <img src="./Image/Scenario_RAG_Comparision.png" width="600">
</p>

<p align="center">
  <img src="./Image/Input_Text_Comparision.png" width="600">
</p>

<p align="center">
  <img src="./Image/Output_Response_Comparision.png" width="600">
</p>

<h2>
  팀원 소개
</h2>

| 이름 | 담당 |
|---|---|
| 김재혁 | 시나리오 RAG (카드 정제, 상태 필터 검색, 골든셋 평가), 게임 엔진·웹 UI |
| 민관기 | 번역 2종 · 6갈래 하이브리드 검색 · LangGraph 근거 검증과 거절 |
| 배준호 | 대화 기억 · NPC 대사와 GM 서술 생성 · 형식 검사 · 게임 화면 |
| 장우창 | 플레이어 입력 의도 분류 · 두 RAG 통합 검색 · LLM 전달 JSON |

## 라이선스 및 출처
- 게임 규칙은 SRD 5.2(CC-BY-4.0)를 기반으로 합니다.
