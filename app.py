"""
FitVision AI – 운동 분류 · 자세 확인 앱 (정리본)

[폴더 구조]
    app.py
    z4/                  config.py, data.py, model.py ...  (최종 모델 Z4 모듈)
    results_z4/best.pt   최종 모델 가중치

[실행]  (이 파일이 있는 폴더에서)
    uv add streamlit torch torchvision ultralytics
    uv run streamlit run app.py

[흐름]
    사진 업로드 → YOLO Pose로 관절 찾기 (자세용)
               → Faster R-CNN 사람 박스 → Z4 전처리 → Z4 모델로 운동 분류
    → 관절 각도 · 자세 판정 → 운동 기록 저장(CSV)

[아직 채워야 하는 곳]  ★ 표시
    - 4번 섹션 POSE_RULES: 운동별 자세 기준 각도
"""

import hashlib
import io
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

import sys
sys.path.insert(0, "C:/Users/toos7/Downloads/z4_modular.zip/z4_modular")

# 최종 모델 Z4 모듈 (학습 때 쓴 코드를 그대로 가져다 씀)
from z4.config import CLASS_NAMES, Z4        # 운동 이름 12개(번호 순서), 전처리 설정값
from z4.data import build_transforms, crop_person
from z4.model import load_plain_resnet18

# =============================================================================
# 1. 경로 · 설정  ← 폴더 구조가 다르면 여기만 고치기
# =============================================================================
APP_DIR = Path(__file__).resolve().parent
FINAL_WEIGHTS = APP_DIR / "results_z4" / "best.pt"   # 최종 모델 Z4 가중치 (EMA, 일반 ResNet18 형식)
LOG_CSV = APP_DIR / "workout_log.csv"              # 운동 기록이 쌓이는 파일
YOLO_POSE = "yolov8n-pose.pt"                      # 관절 모델 (처음 실행 시 자동 다운로드)

UNSURE_PROB = 0.6   # 1등 확률이 이보다 낮으면 "판단 주의" (임시값)
UNSURE_GAP = 0.2    # 1등과 2등 확률 차이가 이보다 작으면 "판단 주의" (임시값)

# YOLO Pose 관절 17개 (COCO 순서)
JOINTS = ["Nose", "Left Eye", "Right Eye", "Left Ear", "Right Ear",
          "Left Shoulder", "Right Shoulder", "Left Elbow", "Right Elbow", "Left Wrist", "Right Wrist",
          "Left Hip", "Right Hip", "Left Knee", "Right Knee", "Left Ankle", "Right Ankle"]
J = {n: i for i, n in enumerate(JOINTS)}
PART_OF = {**{n: "머리" for n in JOINTS[:5]},
           "Left Shoulder": "상체", "Right Shoulder": "상체",
           "Left Elbow": "팔", "Right Elbow": "팔", "Left Wrist": "팔", "Right Wrist": "팔",
           "Left Hip": "골반", "Right Hip": "골반",
           **{n: "하체" for n in JOINTS[13:]}}
PART_COLOR = {"머리": "#F4A261", "상체": "#E76F51", "팔": "#2A9D8F", "골반": "#E9C46A", "하체": "#3A86FF"}
EDGES = [("Nose", "Left Eye"), ("Nose", "Right Eye"), ("Left Eye", "Left Ear"), ("Right Eye", "Right Ear"),
         ("Left Shoulder", "Right Shoulder"),
         ("Left Shoulder", "Left Elbow"), ("Left Elbow", "Left Wrist"),
         ("Right Shoulder", "Right Elbow"), ("Right Elbow", "Right Wrist"),
         ("Left Shoulder", "Left Hip"), ("Right Shoulder", "Right Hip"), ("Left Hip", "Right Hip"),
         ("Left Hip", "Left Knee"), ("Left Knee", "Left Ankle"),
         ("Right Hip", "Right Knee"), ("Right Knee", "Right Ankle")]

# 관절 각도: (끝점, 꼭짓점, 끝점) → 꼭짓점에서 잰 각도
ANGLES = {
    "왼쪽 팔꿈치": ("Left Shoulder", "Left Elbow", "Left Wrist"),
    "오른쪽 팔꿈치": ("Right Shoulder", "Right Elbow", "Right Wrist"),
    "왼쪽 무릎": ("Left Hip", "Left Knee", "Left Ankle"),
    "오른쪽 무릎": ("Right Hip", "Right Knee", "Right Ankle"),
    "왼쪽 골반": ("Left Shoulder", "Left Hip", "Left Knee"),
    "오른쪽 골반": ("Right Shoulder", "Right Hip", "Right Knee"),
    "왼쪽 어깨": ("Left Elbow", "Left Shoulder", "Left Hip"),
    "오른쪽 어깨": ("Right Elbow", "Right Shoulder", "Right Hip"),
}


# =============================================================================
# 2. 최종 모델 Z4 연결 (z4 모듈 사용 · 평가 때와 같은 전처리)
# =============================================================================
@st.cache_resource(show_spinner=False)
def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner="최종 모델(Z4) 불러오는 중…")
def load_final_model():
    """z4.model.load_plain_resnet18: 평가(evaluate.py)와 같은 방식으로 best.pt를 불러옴"""
    return load_plain_resnet18(FINAL_WEIGHTS, get_device())


@st.cache_resource(show_spinner="사람 검출 모델(Faster R-CNN) 불러오는 중… (처음엔 다운로드)")
def load_detector():
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
    return fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT).to(get_device()).eval()


def detect_person(img):
    """z4/person_boxes.py와 같은 규칙: 'person'(라벨 1) 중 점수 > 0.7, 여러 명이면 면적이 가장 큰 사람.
    못 찾으면 None → 학습 때처럼 원본 전체를 사용"""
    import torch
    from torchvision.transforms.functional import to_tensor
    with torch.no_grad():
        o = load_detector()([to_tensor(img).to(get_device())])[0]
    keep = (o["labels"] == 1) & (o["scores"] > Z4.person_score)
    b = o["boxes"][keep].cpu().numpy()
    if len(b) == 0:
        return None
    biggest = int(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).argmax())
    return tuple(float(v) for v in b[biggest])


def classify(img):
    """사람 박스 → 크롭(여백 30%) → 320 패딩 → 정규화 → Z4 모델.
    반환: 운동 확률(12,), 추론 시간(ms), 사람 박스(또는 None)"""
    import torch
    box = detect_person(img)
    eval_tf = build_transforms(Z4)[0]                    # 평가용 변환 (증강 없음)
    x = eval_tf(crop_person(img, box)).unsqueeze(0).to(get_device())
    with torch.no_grad():
        t0 = time.perf_counter()
        logits = load_final_model()(x)
        ms = (time.perf_counter() - t0) * 1000
    return torch.softmax(logits.float(), 1)[0].cpu().numpy(), ms, box


# =============================================================================
# 3. YOLO Pose 관절 · 각도
# =============================================================================
@st.cache_resource(show_spinner="YOLO Pose 불러오는 중… (처음엔 다운로드)")
def load_yolo():
    try:
        from ultralytics import YOLO
    except ImportError:
        return None
    return YOLO(YOLO_POSE)


def yolo_keypoints(img, conf=0.3):
    """가장 큰 사람의 관절 17개 좌표. 신뢰도가 conf보다 낮은 관절은 NaN(없음)"""
    yolo = load_yolo()
    if yolo is None:
        return None, "ultralytics 미설치"
    r = yolo(img, verbose=False)[0]
    if r.keypoints is None or len(r.boxes) == 0:
        return None, "사람을 못 찾음"
    b = r.boxes.xyxy.cpu().numpy()
    biggest = int(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).argmax())
    kp = r.keypoints.xy[biggest].cpu().numpy().astype(float)
    if r.keypoints.conf is not None:
        kp[r.keypoints.conf[biggest].cpu().numpy() < conf] = np.nan
    return kp, "YOLO Pose"


def angle3(a, b, c):
    """세 점 a-b-c에서 b 위치의 2D 각도(°). 점이 없으면 NaN"""
    v1, v2 = np.asarray(a) - b, np.asarray(c) - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if np.isnan(n) or n < 1e-6:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1, 1))))


def trunk_tilt(kp):
    """골반 중심 → 어깨 중심 방향이 수직과 이루는 각 (0° = 서 있음, 90° = 누움)"""
    with np.errstate(all="ignore"):
        sh = np.nanmean([kp[J["Left Shoulder"]], kp[J["Right Shoulder"]]], 0)
        hp = np.nanmean([kp[J["Left Hip"]], kp[J["Right Hip"]]], 0)
    v = sh - hp
    if np.isnan(v).any() or np.linalg.norm(v) < 1e-6:
        return np.nan
    return float(np.degrees(np.arctan2(abs(v[0]), -v[1])))


def joint_angles(kp):
    out = {k: angle3(kp[J[a]], kp[J[b]], kp[J[c]]) for k, (a, b, c) in ANGLES.items()}
    out["몸통 기울기"] = trunk_tilt(kp)
    return out


# =============================================================================
# 4. 자세 판정  ← ★ 기준 각도 채우기
# =============================================================================
# {운동 이름(class_mapping.csv와 똑같이): {각도 이름(ANGLES 또는 "몸통 기울기"): (최소°, 최대°)}}
# 근거(자료 · 데이터)가 정해진 운동만 넣기. 비어 있으면 화면에 "기준 미설정"으로 나옴
POSE_RULES = {
    # "스쿼트": {"왼쪽 무릎": (최소, 최대), "몸통 기울기": (최소, 최대)},
}


def judge_pose(exercise, angles):
    """기준 범위 안이면 OK. 반환: (전체 결과 또는 None, 항목별 표)"""
    rules = POSE_RULES.get(exercise)
    if not rules:
        return None, None
    rows = []
    for name, (lo, hi) in rules.items():
        v = angles.get(name, np.nan)
        result = "측정 불가" if np.isnan(v) else ("OK" if lo <= v <= hi else "확인 필요")
        rows.append(dict(항목=name, 측정값=None if np.isnan(v) else round(v), 기준=f"{lo}~{hi}°", 결과=result))
    table = pd.DataFrame(rows)
    if (table["결과"] == "측정 불가").all():
        return None, table
    return bool((table["결과"] != "확인 필요").all()), table


# =============================================================================
# 5. 운동 기록 (CSV에 누적 → 새로고침해도 남음)
# =============================================================================
def load_log():
    return pd.read_csv(LOG_CSV) if LOG_CSV.exists() else pd.DataFrame()


def save_log(row):
    log = pd.concat([load_log(), pd.DataFrame([row])], ignore_index=True)
    log.to_csv(LOG_CSV, index=False, encoding="utf-8-sig")


# =============================================================================
# 6. 그리기 (관절점 · 뼈대)
# =============================================================================
def _font(size=13):
    for f in ("malgun.ttf", "C:/Windows/Fonts/malgun.ttf", "NanumGothic.ttf", "AppleGothic.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_pose(img, kp, box=None, width=600):
    """이미지 위에 관절점 · 뼈대(부위별 색)와 분류에 쓴 사람 박스(흰색)를 그린다"""
    scale = width / img.width
    canvas = img.resize((width, round(img.height * scale)))
    d = ImageDraw.Draw(canvas)
    if box is not None:
        d.rectangle([v * scale for v in box], outline="white", width=2)
    if kp is None:
        return canvas
    p = kp * scale
    ok = {n: not np.isnan(p[J[n]]).any() for n in JOINTS}
    for a, b in EDGES:
        if ok[a] and ok[b]:
            d.line([tuple(p[J[a]]), tuple(p[J[b]])], fill=PART_COLOR[PART_OF[a]], width=3)
    for n in JOINTS:
        if ok[n]:
            x, y = p[J[n]]
            d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=PART_COLOR[PART_OF[n]], outline="white")
    return canvas


# =============================================================================
# 7. 화면
# =============================================================================
def style():
    st.markdown("""
<style>
.mcard {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: 12px 14px; margin-bottom: 8px;}
.mcard .t {font-size: 12px; opacity: .7;}
.mcard .v {font-size: 22px; font-weight: 700;}
.note {font-size: 12.5px; opacity: .75;}
</style>""", unsafe_allow_html=True)


def mcard(title, value, sub=""):
    st.markdown(f'<div class="mcard"><div class="t">{title}</div><div class="v">{value}</div>'
                f'<div class="note">{sub}</div></div>', unsafe_allow_html=True)


def get_upload():
    """사진을 받아 이미지와 관절을 한 번만 계산해 둔다 (같은 사진이면 다시 계산 안 함)"""
    f = st.file_uploader("운동 사진 (jpg/png)", type=["jpg", "jpeg", "png"])
    if f is None:
        return None
    raw = f.getvalue()
    md5 = hashlib.md5(raw).hexdigest()
    cache = st.session_state.setdefault("uploads", {})
    if md5 not in cache:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")   # 폰 사진 회전 보정
        img.thumbnail((1280, 1280))
        with st.spinner("YOLO Pose로 관절 찾는 중…"):
            kp, how = yolo_keypoints(img)
        cache[md5] = dict(md5=md5, name=f.name, img=img, kp=kp, kp_msg=how)
    return cache[md5]


def page_analyze():
    st.title("🏋️ 운동 분석")
    up = get_upload()
    if up is None:
        st.info("운동하는 사진을 올려 주세요.")
        return
    img, kp = up["img"], up["kp"]

    try:
        with st.spinner("운동 분류 중…"):
            prob, ms, box = classify(img)
    except Exception as ex:  # noqa: BLE001
        st.error(f"분류 실패: {ex}")
        return

    left, right = st.columns(2)
    left.image(img, caption="원본", width="stretch")
    right.image(draw_pose(img, kp, box), width="stretch",
                caption="관절 · 뼈대 (YOLO Pose) + 흰 상자 = 분류에 쓴 사람 영역"
                        + ("" if box is not None else " (사람 미검출 → 원본 전체로 분류)"))
    if kp is None:
        right.warning(f"관절을 찾지 못했어요 ({up['kp_msg']}). 각도와 자세 판정은 건너뜁니다.")

    # 1) 운동 분류
    st.subheader("무슨 운동인가요?")
    names = CLASS_NAMES
    top = prob.argsort()[::-1][:3]
    exercise = names[top[0]]
    unsure = prob[top[0]] < UNSURE_PROB or prob[top[0]] - prob[top[1]] < UNSURE_GAP
    c1, c2 = st.columns([1, 1.4])
    with c1:
        mcard("예측 운동", exercise, f"확률 {prob[top[0]]:.1%} · 추론 {ms:.1f} ms"
              + (" · ⚠️ 판단 주의" if unsure else ""))
    with c2:
        st.markdown("**Top-3**\n\n" + "\n".join(f"{j + 1}. {names[i]} — {prob[i]:.1%}" for j, i in enumerate(top)))
    st.caption("확률은 모델이 얼마나 확신하는지이지, 실제로 맞을 확률이 아니에요.")

    # 2) 관절 각도 · 자세 판정
    angles = joint_angles(kp) if kp is not None else {}
    verdict = None
    if kp is not None:
        st.subheader("관절 각도 (2D)")
        cols = st.columns(5)
        for k, (n, v) in enumerate(angles.items()):
            with cols[k % 5]:
                mcard(n, "-" if np.isnan(v) else f"{v:.0f}°")
        st.caption("사진 평면에서 잰 각도라 촬영 방향에 따라 실제 각도와 다를 수 있어요.")

        st.subheader("자세 판정")
        verdict, table = judge_pose(exercise, angles)
        if table is None:
            st.info(f"'{exercise}'의 자세 기준이 아직 없어요 (POSE_RULES).")
        else:
            if verdict is None:
                st.warning("기준 관절이 보이지 않아 판정할 수 없어요.")
            elif verdict:
                st.success("기준 범위 안이에요 👍")
            else:
                st.error("기준을 벗어난 항목이 있어요.")
            st.dataframe(table, hide_index=True, width="stretch")

    # 3) 기록 저장
    saved = st.session_state.setdefault("saved", set())
    if up["md5"] in saved:
        st.caption("✅ 이 사진은 기록에 저장했어요.")
    elif st.button("운동 기록에 저장"):
        save_log({"시간": datetime.now().strftime("%Y-%m-%d %H:%M"), "파일": up["name"], "운동": exercise,
                  "확률": round(float(prob[top[0]]), 3),
                  "자세": "기준 없음" if verdict is None else ("OK" if verdict else "확인 필요"),
                  **{k: (None if np.isnan(v) else round(v)) for k, v in angles.items()}})
        saved.add(up["md5"])
        st.rerun()


def page_log():
    st.title("📒 운동 기록")
    log = load_log()
    if log.empty:
        st.info("아직 저장한 기록이 없어요.")
        return
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**운동별 횟수**")
        st.dataframe(log["운동"].value_counts().rename("횟수"), width="stretch")
    with c2:
        st.markdown("**전체 기록 (최신순)**")
        st.dataframe(log.iloc[::-1], hide_index=True, width="stretch", height=360)
    st.download_button("기록 CSV 다운로드", log.to_csv(index=False).encode("utf-8-sig"), file_name="workout_log.csv")


PAGES = {"운동 분석": page_analyze, "운동 기록": page_log}


def main():
    st.set_page_config(page_title="FitVision AI", page_icon="🏋️", layout="wide")
    style()
    with st.sidebar:
        st.markdown("### FitVision AI")
        page = st.radio("페이지", list(PAGES), label_visibility="collapsed")
        st.divider()
        ok = lambda b: "✅" if b else "❌"  # noqa: E731
        st.caption(f"{ok(FINAL_WEIGHTS.exists())} 최종 가중치 `results_z4/best.pt`\n\n"
                   f"{ok(load_yolo() is not None)} ultralytics (관절)")
    PAGES[page]()


if __name__ == "__main__":
    main()
