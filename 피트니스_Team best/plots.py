"""학습 곡선·혼동행렬 그림."""

import matplotlib
import numpy as np  # noqa: F401

matplotlib.use("Agg")   # 화면 없이 파일로만 저장 (터미널 실행용)
import matplotlib.pyplot as plt  # noqa: E402

try:
    import koreanize_matplotlib  # noqa: F401
except ImportError:
    pass
plt.rcParams["axes.unicode_minus"] = False


def plot_curves(h, best_epoch, path):
    """학습 곡선 2개를 세로로: 위 = Macro F1, 아래 = Loss.
    - Train(재평가)과 Val은 같은 Epoch의 같은 EMA 가중치로, 증강·Mixup 없는 원본 이미지에서 평가한 값 → 두 선 사이 간격 = 과적합 정도
    - 학습 중 Train loss(Mixup)는 정답 자체가 섞여 있어 0까지 내려갈 수 없음 → 참고용 점선
    - Val(원래 모델)은 EMA 없이 학습 중인 모델 → EMA가 출렁임을 얼마나 줄였는지 참고"""
    b = best_epoch
    fig, axes = plt.subplots(2, 1, figsize=(10, 8.5))
    ax = axes[0]
    ax.plot(h.epoch, h.train_clean_macro_f1, "o-", ms=3, color="gray", label="Train (증강·Mixup 없이 재평가)")
    ax.plot(h.epoch, h.val_macro_f1, "o-", ms=3, color="tab:blue", label="Val (EMA 모델)")
    ax.plot(h.epoch, h.val_macro_f1_raw, ":", lw=1.5, color="tab:blue", label="Val (원래 모델, 참고)")
    ax.fill_between(h.epoch, h.train_clean_macro_f1, h.val_macro_f1, color="tab:red", alpha=.08)   # 과적합 격차 영역
    ax.set_ylim(min(0.6, float(min(h.train_clean_macro_f1.min(), h.val_macro_f1.min())) - 0.02), 1.01)
    ax.set_title(f"Macro F1 (최고 ep {b}: Val {h.val_macro_f1.iloc[b - 1]:.3f} / Train {h.train_clean_macro_f1.iloc[b - 1]:.3f})", fontweight="bold")
    ax = axes[1]
    ax.plot(h.epoch, h.train_clean_loss, "o-", ms=3, color="gray", label="Train (증강·Mixup 없이 재평가)")
    ax.plot(h.epoch, h.train_loss, "--", lw=1, color="silver", label="Train (학습 중, Mixup) — 참고")
    ax.plot(h.epoch, h.val_loss, "o-", ms=3, color="tab:blue", label="Val (EMA 모델)")
    ax.fill_between(h.epoch, h.train_clean_loss, h.val_loss, color="tab:red", alpha=.08)
    ax.set_title(f"Loss (최고 ep {b}: Val {h.val_loss.iloc[b - 1]:.3f} / Train {h.train_clean_loss.iloc[b - 1]:.3f})", fontweight="bold")
    for a in axes:
        a.axvline(b, color="k", ls=":", lw=1)   # 최고 Epoch (저장된 가중치)
        a.set_xlabel("epoch"); a.grid(alpha=.3); a.legend(fontsize=8)
    fig.suptitle("Z4 학습 곡선", fontsize=12)
    fig.tight_layout(h_pad=2.0)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_confusion(cm, short_names, title, path):
    """혼동행렬: 색 = 행(정답) 기준 비율, 숫자 = 장수. 대각선 밖 빨간 숫자 = 오분류."""
    n = len(short_names)
    rn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(9.5, 8))
    ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    for a in range(n):
        for c in range(n):
            if cm[a, c]:
                ax.text(c, a, cm[a, c], ha="center", va="center", fontsize=7.5,
                        color="white" if rn[a, c] > 0.5 else ("#d62728" if a != c else "black"))
    ax.set_xticks(range(n)); ax.set_xticklabels(short_names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(short_names, fontsize=8)
    ax.set_xlabel("예측"); ax.set_ylabel("정답"); ax.set_title(title, fontweight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
