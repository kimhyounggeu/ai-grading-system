# -*- coding: utf-8 -*-
# streamlit_app.py  (OpenAI 버전)

import streamlit as st
import pandas as pd
import io
import traceback
import json
import time
from typing import Dict, Any
from openai import OpenAI

# ===== 페이지 설정 =====
st.set_page_config(page_title="AI 기반 학생 활동 채점 시스템 (OpenAI)", layout="wide")

@st.cache_resource
def init_openai_client(api_key: str):
    """OpenAI API 클라이언트를 초기화함."""
    if not api_key:
        return None
    try:
        client = OpenAI(api_key=api_key)
        return client
    except Exception as e:
        st.error(f"OpenAI 클라이언트 초기화 중 오류 발생: {e}")
        return None

# ===== 채점 기준 =====
GRADING_CRITERIA = {
    '수학적_모델': {
        '기본점수': 1,
        '평가요소': [
            '제출된 모델을 AI가 분석하여 지수/로그/삼각함수/수열(시그마) 중 하나로 분류하는가?'
        ]
    },
    '주제선정이유': {
        '기본점수': 1,
        '평가요소': [
            '작성된 수학적 모델이 수학 I의 주요 개념(지수, 로그, 삼각함수, 수열)에 해당하고, 주제 선정 이유가 120자 이상으로 구체적으로 작성되었는가?'
        ]
    },
    '모델에_대한_수학적_설명': {
        '기본점수': 1,
        '평가요소': [
            '학생이 자신이 세운 수학적 모델에 사용된 변수를 정의하였는가?'
        ]
    },
    '수학적_모델_검증_과정': {
        '기본점수': 1,
        '평가요소': [
            '학생이 앞에서 제시한 수학적 모델에 값을 대입하여 계산하는 과정을 보여주었는가? (수식 유도나 모델 검증 과정은 없어도 됨)'
        ]
    },
    '수학적_모델_검증_의미': {
        '기본점수': 1,
        '평가요소': [
            '모델의 계산 결과나 변수, 또는 그에 대한 학생의 생각/추론 등 모델에 대한 해석을 조금이라도 작성하였는가?'
        ]
    },
    '주제탐구를_하며_배운점_및_개선할_점': {
        '기본점수': 1,
        '평가요소': [
            "'배운 점'과 '개선할 점' 부분이 각각 띄어쓰기 포함 60글자 이상으로 작성되었는가?"
        ]
    }
}

# ===== OpenAI 호출 공통 함수 =====
def call_openai_json(client: OpenAI, model: str, prompt: str, json_schema: Dict[str, Any], max_retries: int = 3) -> Dict[str, Any]:
    """Responses API + Structured Outputs로 JSON 보장 호출."""
    for attempt in range(max_retries):
        try:
            resp = client.responses.create(
                model=model,
                input=prompt,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "GradingResult", "schema": json_schema, "strict": True}
                },
                temperature=0
            )

            # 1) Structured Outputs: parsed 객체 우선 사용
            try:
                parsed = resp.output[0].content[0].parsed
                return parsed  # 이미 dict 형태임
            except Exception:
                pass

            # 2) 텍스트 경로(구조화 미적용/혼합 대비)
            try:
                text = resp.output[0].content[0].text
                return json.loads(text)
            except Exception:
                pass

            # 3) (구버전 호환) output_text 존재 시 사용
            text = getattr(resp, "output_text", None)
            if text:
                return json.loads(text)

            # 4) 모두 실패 시 예외 유도
            raise RuntimeError("No parsed/text payload on Responses API result")
            
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(0.8)
            else:
                return {"score": 0, "feedback": "AI 채점 오류로 기본 점수 처리함.", "classification": "분류 오류"}

# ===== 항목별 채점기능 =====
def grade_with_ai(client, model_name, category, text):
    """일반 0/1 점수 + 피드백 채점."""
    if not isinstance(text, str) or not text.strip():
        return {'score': 0, 'feedback': '제출된 내용이 없음.'}

    schema = {
        "type": "object",
        "properties": {
            "score": {"type": "integer", "enum": [0, 1]},
            "feedback": {"type": "string"}
        },
        "required": ["score", "feedback"],
        "additionalProperties": False
    }

    evaluation_points = "\n- ".join(GRADING_CRITERIA[category]['평가요소'])
    prompt = f"""
You are a high school math teacher. Evaluate the student's response against the rubric.

[Category]
{category}

[Rubric]
- {evaluation_points}

[Student response]
\"\"\"{text}\"\"\" 

[Scoring rule]
- Give 1 if the rubric is satisfied, else 0.
- Respond ONLY as JSON with keys: score (0 or 1), feedback (one concise sentence explaining the reason).
"""
    return call_openai_json(client, model_name, prompt, schema)

def classify_and_grade_model(client, model_name, category, text):
    """수학적 모델 분류 + 0/1 점수."""
    if not isinstance(text, str) or not text.strip():
        return {'score': 0, 'feedback': '제출된 내용이 없음.', 'classification': '내용 없음'}

    schema = {
        "type": "object",
        "properties": {
            "classification": {
                "type": "string",
                "enum": ["지수함수", "로그함수", "삼각함수", "수열(시그마)", "관련 없음", "판단 불가"]
            },
            "score": {"type": "integer", "enum": [0, 1]},
            "feedback": {"type": "string"}
        },
        "required": ["classification", "score", "feedback"],
        "additionalProperties": False
    }

    prompt = f"""
You are a high school math teacher and modeling expert.
Analyze the student's mathematical model text and classify it.

[Target classes]
- 지수함수, 로그함수, 삼각함수, 수열(시그마), 관련 없음, 판단 불가

[Scoring]
- If classified as one of 지수함수/로그함수/삼각함수/수열(시그마) -> score = 1
- Else (관련 없음/판단 불가) -> score = 0

[Student model]
\"\"\"{text}\"\"\" 

Respond ONLY as JSON with keys: classification, score, feedback (one sentence including the class).
"""
    return call_openai_json(client, model_name, prompt, schema)

def grade_reason_with_dependency(client, model_name, category, text, model_classification):
    """주제선정이유: 분류 결과 + 120자 조건 모두 충족 시 1점."""
    if not isinstance(text, str) or not text.strip():
        return {'score': 0, 'feedback': '제출된 내용이 없음.'}

    is_model_valid = model_classification in ['지수함수', '로그함수', '삼각함수', '수열(시그마)']
    is_length_valid = len(text) >= 120

    schema = {
        "type": "object",
        "properties": {
            "score": {"type": "integer", "enum": [0, 1]},
            "feedback": {"type": "string"}
        },
        "required": ["score", "feedback"],
        "additionalProperties": False
    }

    prompt = f"""
You are a high school math teacher. Evaluate the student's 'reason for topic selection'
using the TWO conditions below. Both must be satisfied to award 1 point.

[Condition A: model class valid?]
- Current model classification: {model_classification}
- Valid classes: 지수함수/로그함수/삼각함수/수열(시그마)
- Status: {"충족" if is_model_valid else "미충족"}

[Condition B: length >= 120?]
- Current length: {len(text)}
- Status: {"충족" if is_length_valid else "미충족"}

[Student text]
\"\"\"{text}\"\"\" 

[Scoring]
- If A and B are both satisfied -> score=1 else 0.
- Respond ONLY as JSON with keys: score, feedback (one concise sentence including the condition results).
"""
    return call_openai_json(client, model_name, prompt, schema)

def grade_learned_points(client, model_name, category, text):
    """배운점/개선할 점: 각 60자 이상 모두 충족 시 1점."""
    if not isinstance(text, str) or not text.strip():
        return {'score': 0, 'feedback': '제출된 내용이 없음.'}

    parts = text.split('개선할 점')
    learned_text = parts[0].replace('배운 점', '').strip()
    improvement_text = parts[1].strip() if len(parts) > 1 else ""

    is_learned_valid = len(learned_text) >= 60
    is_improvement_valid = len(improvement_text) >= 60

    schema = {
        "type": "object",
        "properties": {
            "score": {"type": "integer", "enum": [0, 1]},
            "feedback": {"type": "string"}
        },
        "required": ["score", "feedback"],
        "additionalProperties": False
    }

    prompt = f"""
You are a high school math teacher. Evaluate the student's '배운 점' and '개선할 점'.

[Rules]
- '배운 점' length >= 60? -> {"충족" if is_learned_valid else "미충족"} (len={len(learned_text)})
- '개선할 점' length >= 60? -> {"충족" if is_improvement_valid else "미충족"} (len={len(improvement_text)})
- Award 1 point only if BOTH are satisfied, else 0.

[Original text]
\"\"\"{text}\"\"\" 

Respond ONLY as JSON with keys: score, feedback (one concise sentence stating the grounds).
"""
    return call_openai_json(client, model_name, prompt, schema)

# ===== UI =====
st.title("AI 기반 학생 활동 채점 시스템 (OpenAI, v5.0)")
st.caption(f"현재 시간: {pd.Timestamp.now(tz='Asia/Seoul').strftime('%Y-%m-%d %H:%M:%S %Z')}")

if 'grading_results' not in st.session_state: st.session_state.grading_results = None
if 'client' not in st.session_state: st.session_state.client = None

with st.sidebar:
    st.header("설정")
    st.subheader("1. OpenAI API 설정")
    api_key_input = st.text_input("OpenAI API 키를 입력하세요", type="password")

    model_name = st.selectbox(
        "모델 선택",
        options=["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],  # ✅ 올바른 모델명
        index=0,
        help="비용/속도 균형: gpt-5-mini (권장). 고정밀: gpt-4o."
    )

    if api_key_input:
        st.session_state.client = init_openai_client(api_key_input)
        if st.session_state.client:
            st.success("OpenAI API Key 유효함")
    else:
        st.warning("OpenAI API Key를 입력해주세요")

    st.divider()
    st.subheader("2. AI 채점 기준 (총점 10점)")
    st.write("기본 4점에서 시작, 각 항목 충족 시 1점씩 추가됨.")
    for category, criteria in GRADING_CRITERIA.items():
        with st.expander(f"**{category}** (+{criteria['기본점수']}점)"):
            for element in criteria['평가요소']:
                st.write(f"- {element}")

st.header("학생 활동 엑셀 파일 업로드")
st.info("학생 활동 내용이 담긴 엑셀 파일을 업로드해주세요. (xlsx, xls)")
uploaded_excel_file = st.file_uploader("엑셀 파일을 여기에 업로드하세요.", type=['xlsx', 'xls'])

if uploaded_excel_file:
    if st.button("AI 채점 시작하기"):
        if not st.session_state.client:
            st.error("OpenAI API 키를 먼저 설정해주세요.")
        else:
            try:
                df = pd.read_excel(uploaded_excel_file, dtype=str).fillna('')
                results_list = []
                total_rows = len(df)
                progress_bar = st.progress(0)
                status_text = st.empty()

                for i, row in df.iterrows():
                    student_name = row.get('학번_이름', f'학생 {i+1}')
                    status_text.text(f"AI 분석 중: {student_name} ({i+1}/{total_rows})...")
                    student_data = row.to_dict()
                    total_score = 4
                    result_row = {'학번_이름': student_name}
                    model_classification = "N/A"

                    for category, criteria in GRADING_CRITERIA.items():
                        # 열 매핑
                        source_column = '수학적_모델_검증과정' if category in ['수학적_모델_검증_과정', '수학적_모델_검증_의미'] else category
                        student_text = student_data.get(source_column, "")
                        student_text = student_text.replace('\n', ' ').replace('\r', ' ')

                        # 항목별 채점
                        if category == '수학적_모델':
                            ai_result = classify_and_grade_model(st.session_state.client, model_name, category, student_text)
                            model_classification = ai_result.get('classification', 'N/A')
                            result_row[f'{category}_분류'] = model_classification
                        elif category == '주제선정이유':
                            ai_result = grade_reason_with_dependency(st.session_state.client, model_name, category, student_text, model_classification)
                        elif category == '주제탐구를_하며_배운점_및_개선할_점':
                            ai_result = grade_learned_points(st.session_state.client, model_name, category, student_text)
                        else:
                            ai_result = grade_with_ai(st.session_state.client, model_name, category, student_text)

                        score = int(ai_result.get('score', 0))
                        feedback = ai_result.get('feedback', '오류')
                        total_score += score
                        result_row[f'{category}_점수'] = score
                        result_row[f'{category}_피드백'] = feedback
                        time.sleep(0.2)  # 과도한 호출 방지

                    result_row['총점'] = total_score
                    results_list.append(result_row)
                    progress_bar.progress((i + 1) / total_rows)

                status_text.success("모든 학생의 AI 채점이 완료되었음.")
                st.session_state.grading_results = pd.DataFrame(results_list)

            except Exception as e:
                st.error(f"파일 처리 중 오류 발생: {e}")
                st.code(traceback.format_exc())

# ===== 결과 표시/다운로드 =====
if st.session_state.grading_results is not None and not st.session_state.grading_results.empty:
    st.header("채점 결과")
    results_df = st.session_state.grading_results

    ordered_cols = ['학번_이름', '총점']
    for category in GRADING_CRITERIA.keys():
        ordered_cols.append(f'{category}_점수')
        if category == '수학적_모델':
            ordered_cols.append(f'{category}_분류')
        ordered_cols.append(f'{category}_피드백')
    final_cols = [c for c in ordered_cols if c in results_df.columns]
    st.dataframe(results_df[final_cols], use_container_width=True)

    output_excel = io.BytesIO()
    with pd.ExcelWriter(output_excel, engine='xlsxwriter') as writer:
        results_df.to_excel(writer, index=False, sheet_name='AI_Grading_Results')
        ws = writer.sheets['AI_Grading_Results']
        for idx, col_name in enumerate(results_df.columns):
            series = results_df[col_name].astype(str)
            max_len = 50 if '피드백' in str(col_name) else max(series.map(len).max(), len(str(col_name))) + 2
            ws.set_column(idx, idx, max_len)

    st.download_button(
        label="결과 전체를 Excel 파일로 다운로드",
        data=output_excel.getvalue(),
        file_name='AI_채점_결과(OpenAI).xlsx',
        mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )
