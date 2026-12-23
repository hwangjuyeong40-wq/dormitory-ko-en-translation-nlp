"""
제2외성생활관 안내 번역기 — 한국어 → 영어
황주영 · 맞춤형 AI 언어번역기 제작 (류법모 교수) · 부산외국어대학교

Hugging Face Space (ZeroGPU) 와 로컬/Colab 양쪽에서 돌아갑니다.
  - Space  : SPACE_ID 환경변수가 있어 ON_SPACE=True, @spaces.GPU 로 GPU 를 빌림
  - 로컬    : spaces 패키지가 없으므로 데코레이터가 무시되고 CPU/GPU 로 그냥 실행
"""
import os
import re
import csv
import time
import datetime

import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ──────────────────────────────────────────────────────────────
# 설정 — 바꿀 곳은 MODEL_ID 한 줄뿐
# ──────────────────────────────────────────────────────────────
MODEL_ID = os.environ.get("MODEL_ID", "JuyeongHwang/bufs-dorm-ko-en")

APP_TITLE = "제2외성생활관 안내 번역기"
SUBTITLE = "황주영 · 부산외국어대학교 · 한국어 → 영어"
MODEL_VERSION = "v1 (run6, 2단계 학습)"
MAX_CHARS = 300

# 8주차 eval_config.json 과 동일하게 고정 — 평가 때와 같은 설정이어야 점수가 의미를 가진다
GEN = {"num_beams": 4, "do_sample": False, "max_new_tokens": 128, "max_input_length": 128}

ON_SPACE = os.environ.get("SPACE_ID") is not None

# ZeroGPU 는 요청이 올 때만 GPU 를 붙여준다. 로컬에는 spaces 가 없으므로 빈 데코레이터로 대체.
try:
    import spaces

    gpu = spaces.GPU
except Exception:
    def gpu(func):
        return func

# ──────────────────────────────────────────────────────────────
# 모델 — 앱이 켜질 때 한 번만 올린다 (요청마다 올리면 매번 수십 초)
# ──────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID).eval()
if not ON_SPACE and torch.cuda.is_available():
    model = model.to("cuda")

_on_gpu = False


@gpu
def translate_core(texts):
    global model, _on_gpu
    if ON_SPACE and not _on_gpu and torch.cuda.is_available():
        model = model.to("cuda")      # ZeroGPU 는 이 함수 안에서야 GPU 가 붙는다
        _on_gpu = True
    batch = tokenizer(
        texts, return_tensors="pt", padding=True,
        truncation=True, max_length=GEN["max_input_length"],
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **batch,
            num_beams=GEN["num_beams"],
            do_sample=GEN["do_sample"],
            max_new_tokens=GEN["max_new_tokens"],
        )
    return tokenizer.batch_decode(out, skip_special_tokens=True)


# ──────────────────────────────────────────────────────────────
# 입력 검증
# ──────────────────────────────────────────────────────────────
HANGUL = re.compile(r"[가-힣]")
LATIN = re.compile(r"[A-Za-z]")
PII = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.]+"            # 이메일
    r"|(?<!\d)0\d{1,2}-\d{3,4}-\d{4}(?!\d)"  # 전화번호
    r"|(?<!\d)20\d{6}(?!\d)"              # 학번
)


def hangul_ratio(text):
    h, l = len(HANGUL.findall(text)), len(LATIN.findall(text))
    return h / (h + l) if (h + l) else 0.0


def validate_input(text):
    t = re.sub(r"\s+", " ", text or "").strip()
    if not t:
        return False, "⚠️ 번역할 문장을 입력해 주세요."
    if len(t) > MAX_CHARS:
        return False, f"⚠️ {MAX_CHARS}자 이하로 입력해 주세요. (현재 {len(t)}자)"
    if hangul_ratio(t) < 0.3:
        return False, "⚠️ 한국어 문장을 입력해 주세요. 이 번역기는 한국어→영어 전용입니다."
    return True, t


# ── 시각 환산 후처리 ───────────────────────────────────────────
# 모델이 "17시"를 "7 p.m." 처럼 잘못 환산하는 경우가 남아 있다.
# 24시간 → 12시간은 정답이 산술적으로 하나뿐이라 규칙으로 교정할 수 있다.
# (용어 표기는 정답이 여러 개여서 후처리하면 오히려 나빠진다 — README 참조)
# 원문과 출력에 시각이 각각 하나일 때만 손대는 보수적인 규칙.
HOUR_KO = re.compile(r"(?<!\d)(\d{1,2})\s*시(?!간)")
TIME_EN = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.m\.|p\.m\.)", re.I)


def fix_time(src, out):
    hours = [int(h) for h in HOUR_KO.findall(src) if 13 <= int(h) <= 24]
    if len(hours) != 1:
        return out, False
    matches = list(TIME_EN.finditer(out))
    if len(matches) != 1:
        return out, False
    h = hours[0]
    want = f"{12 if h == 24 else h - 12} p.m."
    m = matches[0]
    if m.group(0).strip().lower() == want.lower():
        return out, False
    return out[:m.start()] + want + out[m.end():], True


def translate_app(text):
    ok, result = validate_input(text)
    if not ok:
        return "", result
    t0 = time.perf_counter()
    try:
        output = translate_core([result])[0]
    except Exception as e:
        return "", f"❌ 번역 중 오류가 발생했습니다 ({type(e).__name__}). 잠시 후 다시 시도해 주세요."
    output, fixed = fix_time(result, output)
    info = f"⏱ {time.perf_counter() - t0:.2f}초 · 모델 {MODEL_VERSION}"
    if fixed:
        info += " · 🕐 시각 표기 자동 교정됨"
    if PII.search(result):
        info += " · ⚠️ 전화번호·이메일·학번이 포함된 것 같아요. 개인정보는 입력하지 마세요."
    return output, info


def count_chars(text):
    return f"{len(text or '')} / {MAX_CHARS}자"


# ──────────────────────────────────────────────────────────────
# 피드백 — Space 의 디스크는 재시작하면 비워지므로 참고용 기록일 뿐
# ──────────────────────────────────────────────────────────────
FEEDBACK_CSV = "feedback.csv"


def log_feedback(rating, text, output):
    if not (text or "").strip():
        return "번역을 먼저 해 주세요."
    try:
        new = not os.path.exists(FEEDBACK_CSV)
        with open(FEEDBACK_CSV, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "rating", "input", "output", "model"])
            w.writerow([datetime.datetime.now().isoformat(timespec="seconds"),
                        rating, text, output, MODEL_VERSION])
    except Exception:
        pass        # 기록 실패가 앱을 멈추게 해서는 안 된다
    return f"피드백 고마워요! ({rating})"


EXAMPLES = [
    "네 택배함에서 찾아가시면 됩니다.",
    "청소검사를 다시 하겠습니다.",
    "방 번호와 이름을 카드재발급명단에 작성해주세요.",
    "저희는 식비가 없습니다. 관리비와 보증금만 받고 있습니다. 식대 관련 문의는 교내기숙사로 문의 부탁드립니다.",
    "내일 퇴사할때 방 안의 냉장고 플러그를 뽑고 창문을 닫은 후 모든 짐을 다 정리한 상태로 나가주시기 바랍니다.",
]

with gr.Blocks(title=APP_TITLE) as demo:
    gr.Markdown(f"# {APP_TITLE}\n{SUBTITLE} · 모델 {MODEL_VERSION}")

    with gr.Row():
        with gr.Column():
            inp = gr.Textbox(label="한국어 문장", lines=4,
                             placeholder="번역할 문장을 입력하세요")
            counter = gr.Markdown(f"0 / {MAX_CHARS}자")
            btn = gr.Button("번역하기", variant="primary")
        with gr.Column():
            out = gr.Textbox(label="영어 번역", lines=4, interactive=False)
            info = gr.Markdown()
            with gr.Row():
                up = gr.Button("👍 좋아요")
                down = gr.Button("👎 이상해요")
            fb = gr.Markdown()

    gr.Markdown("**예제 문장**")
    gr.Examples(EXAMPLES, inputs=inp)

    gr.Markdown(
        "⚠️ 자동 번역은 틀릴 수 있습니다. 중요한 안내는 담당자가 확인한 뒤 전달하세요. "
        "개인정보(이름·학번·전화번호·호실)는 입력하지 마세요.\n\n"
        "학습 데이터 925쌍 + 타 도메인 1,400쌍 · test 127문장 기준 BLEU 30.57 / chrF 54.05\n\n"
        "이 앱에는 24시간 → 12시간 시각 환산 후처리가 적용되어 있습니다."
    )

    inp.change(count_chars, inp, counter)
    btn.click(translate_app, inp, [out, info], api_name="translate")
    inp.submit(translate_app, inp, [out, info])
    up.click(lambda t, o: log_feedback("good", t, o), [inp, out], fb)
    down.click(lambda t, o: log_feedback("bad", t, o), [inp, out], fb)

if __name__ == "__main__":
    demo.launch()
