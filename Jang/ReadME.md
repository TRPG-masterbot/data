<h3>Input_Code_0.2.ipynb    -- (2026_12_07 업로드)</h3>

<ul>
  <li>
    <small>가중치 키워드 검색 기능 추가 (가중치 적용된 최고 점수 적용)</small>
  </li>
  <li>
    <small>벡터 유사도 검색 기능 추가 (코사인 유사도 >= 0.75)</small>
  </li>
  <li>
    <small>입력 목적 분석 기능 추가</small>
  </li>
  <li>
    <small>단일 사용자 입력 의도 분류 코드로 통합 코드 업로드 필요</small>
  </li>
  <li>
    <small>이전 버전보다 F1 Score 60%p 상승 효과를 보임</small>
  </li>
</ul>

<h3>Input_Code_0.14_ver.ipynb    -- (2026_11_23 업로드)</h3>

<ul>
  <li>
    <small>불필요한 테스트 코드 정리</small>
  </li>
  <li>
    <small>주석 추가 및 오류 수정</small>
  </li>
  <li>

  </li>
  <li>
    <small>---- (2026_11_20 업로드) ----</small>
  </li>
  <li>
    <small>테스트 코드 정리 및 코드 이해를 위한 주석 추가 (일부 코드 제외)</small>
  </li>
  <li>
    <small>키워드를 통한 '입력 의도' 판단 함수 추가</small>
  </li>
  <li>
    <small>LLM (Qwen2.5:14B)을 이용한 패턴 기반 분류의 한계 개선</small>
  </li>
  <li>
    <small>AI 생성 코드로 구현 가능성 확인 - 추후 수정 및 코드 이해 / 주석 추가 예정</small>
  </li>
  <li>

  </li>
  <li>
    <small>---- (2026_11_19 업로드) ----</small>
  </li>
  <li>
    <small>0.13 version을 기반으로 개선됨.</small>
  </li>
  <li>
    <small>테스트 코드 정리 및 코드 이해를 위한 주석 추가</small>
  </li>
</ul>

<h3>Input_Code_0.1_ver.ipynb    -- (2026_11_17 업로드)</h3>

<ul>
  <li>
    <small>불필요한 테스트 코드 정리</small>
  </li>
  <li>

  </li>
  <li>
    <small>---- (2026_11_13 업로드) ----</small>
  </li>
  <li>
    <small>RULE / SCENARIO RAG .py 파일로 import</small>
  </li>
  <li>
    <small>RAG 초기화</small>
  </li>
  <li>
    <small>입력 처리 (main.py)</small>
  </li>
  <li>
    <small>입력 데이터 분석 (RULE, SCENARIO, BOTH) - (query_router.py)</small>
  </li>
  <li>
    <small>RAG 내부의 함수로 검색 ( rule_rag.retrieve() , sce_rag.retrieve() )</small>
  </li>
  <li>
    <small>검색 결과 통합 (rag_bridge.py)</small>
  </li>
  <li>
    <small>LLM 에게 최종 Context 전달 (handoff.py)</small>
  </li>
  <li>
    <small>AI 생성 코드로 불안정한 상태 - 추후 코드 수정 및 재구축 예정</small>
  </li>
  <li>

  </li>
  <li>
    <small>---- (2026_11_12 업로드) ----</small>
  </li>
  <li>
    <small>RULE / SCENARIO RAG 키워드 검색 / 벡터 기반 검색 함수</small>
  </li>
  <li>
    <small>통합된 JSON 파일을 생성</small>
  </li>
  <li>
    <small>다중 질의 생성 / DUAL RAG 검색 / Context 정리 / RRF</small>
  </li>
  <li>
    <small>시나리오 RAG 부분과 RRF 부분부터 블랙박스 형태로 작성해 불안정한 상태</small>
  </li>
</ul>

<h3>Prototype_Code_0.3_ver.ipynb    -- (2026_11_11 업로드)</h3>

<ul>
  <li>
    <small>0.2 version을 기반으로 개선됨.</small>
  </li>
  <li>
    <small>캐릭터 상태창 추가</small>
  </li>
  <li>
    <small>NPC의 행동 제안 프롬프트 추가</small>
  </li>
  <li>
    <small>한국어 교정 함수 개선 (temperature, top_p)</small>
  </li>
</ul>

<h3>Prototype_Code_0.2_ver.ipynb    -- (2026_11_06 업로드)</h3>

<ul>
  <li>
    <small>0.1 version을 기반으로 개선됨.</small>
  </li>
  <li>
    <small>정해진 조건에 따른 시나리오를 AI가 직접 생성(JSON)</small>
  </li>
  <li>
    <small>한국어 교정 함수 추가 (한자 / 영어 부분)</small>
  </li>
  <li>
    <small>대화형 텍스트 출력 방식으로 변경 (실시간 스트리밍)</small>
  </li>
  <li>
    <small>검증 기능 일부 개선</small>
  </li>
</ul>

<h3>Prototype Code_0.1_ver.ipynb    -- (2026_11_05 업로드)</h3>

<ul>
  <li>
    <small>Qwen3.5-9B AI 모델 / intfloat/multilingual-e5-small 임베딩 모델 / Chroma 벡터 DB 사용</small>
  </li>
  <li>
    <small>Github를 통해 RULE / Scenario 데이터 다운로드</small>
  </li>
  <li>
    <small>Document 변환 / Chunk 분할 / 데이터 전처리 / 고유 ID 및 메타데이터, 컬렉션 생성</small>
  </li>
  <li>
    <small>Cosine 유사도 검색 / Dual RAG 게임 마스터 구성</small>
  </li>
  <li>
    <small>Gradio 임시 웹 UI</small>
  </li>
</ul>

<h3>Test_Code.ipynb    -- (2026_11_04 업로드)</h3>

<ul>
  <li>
    <small>Qwen3.5 0.8B 사용</small>
  </li>
  <li>
    <small>Github 에 업로드된 스페인어 - 한국어 번역 RULE 사용</small>
  </li>
</ul>

<h3>TRPG_test.ipynb    -- (2026_10_29 업로드)</h3>

<ul>
  <li>
    <small>AI 생성으로 작동 테스트한 TRPG_MASTERBOT 파이썬 코드</small>
  </li>
  <li>
    <small>L4 GPU / Qwen3.5-9B 모델 사용 + 임베딩 모델(sentence-transformers/ , paraphrase-multilingual-MiniLM-L12-v2)</small>
  </li>
  <li>
    <small>한국어 번역 RULE RAG / 시나리오 RAG 사용</small>
  </li>
</ul>
