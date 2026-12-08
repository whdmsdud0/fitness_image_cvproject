"""Z4 학습 → Val 평가 → 과적합 점검 → 학습 곡선 저장.

    python -m z4.train --data-dir ../fitness_re_dataset --out results_z4
    python -m z4.train --data-dir ../fitness_re_dataset --out results_z4 --workers 2   # 메모리 오류가 나면

결과 (<out>/):
    best.pt               최고 Epoch의 EMA 가중치 (일반 ResNet18 형식)
    history.csv           Epoch별 Train(학습 중, Mixup) loss · Train(증강·Mixup 없이 재평가) loss/F1 · Val loss/Acc/F1
    summary.json          최고 F1, 마지막 5 Epoch 평균, 과적합 격차, 클래스별 지표, 설정
    val_predictions.csv   Val 예측 (오분류 분석용)
    learning_curves.png   학습 곡선 (위 Macro F1, 아래 Loss)
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from z4.config import CLASS_NAMES, Z4
from z4.data import FitnessDataset, build_transforms, load_metadata, make_loader
from z4.engine import compute_metrics, run_epoch, set_seed
from z4.model import build_ema, build_model, load_plain_resnet18, plain_state_dict
from z4.person_boxes import ensure_boxes
from z4.plots import plot_curves


def train(data_dir: Path, out: Path, workers: int = 8, cfg=Z4) -> dict:
    """Z4 학습 전체: 데이터 점검 → 사람 박스 → 학습(20 Epoch) → 최고 Epoch 저장 → Val 예측·과적합 점검 → 학습 곡선.
    결과를 out 폴더에 저장하고 summary(dict)를 돌려줌."""
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"데이터 {data_dir} | 결과 {out} | device {device} | torch {torch.__version__}")

    # ── 1. 데이터: 불러오기·누수 점검 → Train/Val 나누기 (Test는 학습·모델 선택에 쓰지 않음) ──
    meta = load_metadata(data_dir)
    tr_df, va_df = meta[meta.split == "train"], meta[meta.split == "val"]
    print(f"Train {len(tr_df):,}장 / Val {len(va_df):,}장 | 누수 점검 통과")
    boxes = ensure_boxes(meta, data_dir, out, device)   # 사람 박스 (없으면 검출, 있으면 재사용)

    # ── 2. 재현성 고정 후 DataLoader 3개 ──
    set_seed(cfg.seed)
    eval_tf, train_tf = build_transforms(cfg)
    tr_loader = make_loader(FitnessDataset(tr_df, data_dir, boxes, train_tf), True, workers, cfg)
    va_loader = make_loader(FitnessDataset(va_df, data_dir, boxes, eval_tf), False, workers, cfg)
    # 과적합 점검·학습 곡선용: Train을 증강·Mixup 없이 (Val과 같은 조건으로) 다시 평가할 때 사용
    trc_loader = make_loader(FitnessDataset(tr_df, data_dir, boxes, eval_tf), False, workers, cfg)

    # ── 3. 모델·학습 도구 ──
    model, groups = build_model(cfg)        # ResNet18 Full FT + Dropout, 학습률 2그룹 (fc 1e-3 / 백본 1e-4)
    model.to(device)
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    ema = build_ema(model, cfg)             # 평가·저장에 쓸 EMA 모델
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)   # 학습률을 20 Epoch에 걸쳐 0까지 줄임
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")              # AMP(float16)용
    criterion = nn.CrossEntropyLoss()

    # ── 4. 학습 루프: 조기 종료 없이 끝까지, Val Macro F1이 가장 높은 Epoch의 EMA 가중치를 저장 ──
    history, best, best_f1, t0 = [], None, -1.0, time.perf_counter()
    for ep in range(1, cfg.epochs + 1):
        te = time.perf_counter()
        tr = run_epoch(model, tr_loader, criterion, device, optimizer, scaler, cfg.mixup_alpha, ema)   # 학습 (증강 + Mixup)
        va_raw = run_epoch(model, va_loader, criterion, device)    # 참고: EMA 없는 원래 모델
        va = run_epoch(ema, va_loader, criterion, device)          # 평가·저장은 EMA 모델
        trc = run_epoch(ema, trc_loader, criterion, device)        # 같은 EMA 모델로 Train 재평가
        scheduler.step()   # Epoch이 끝날 때마다 학습률 감소
        m_va, m_trc = compute_metrics(va["y"], va["pred"]), compute_metrics(trc["y"], trc["pred"])
        history.append({"epoch": ep, "train_loss": tr["loss"], "train_clean_loss": trc["loss"], "train_clean_macro_f1": m_trc["macro_f1"],
                        "val_loss": va["loss"], "val_acc": m_va["accuracy"], "val_macro_f1": m_va["macro_f1"],
                        "val_macro_f1_raw": compute_metrics(va_raw["y"], va_raw["pred"])["macro_f1"],
                        "lr_head": optimizer.param_groups[0]["lr"], "sec": time.perf_counter() - te})
        h = history[-1]
        print(f"  ep {ep:>2} | train(Mixup) loss {h['train_loss']:.4f} | train(재평가) F1 {h['train_clean_macro_f1']:.4f} "
              f"| val loss {h['val_loss']:.4f} acc {h['val_acc']:.4f} F1 {h['val_macro_f1']:.4f} | {h['sec']:.0f}s", flush=True)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)   # 매 Epoch 저장 (중간에 멈춰도 기록이 남게)
        if m_va["macro_f1"] > best_f1:   # 지금까지 가장 좋으면 EMA 가중치 저장
            best_f1, best = m_va["macro_f1"], {"epoch": ep, "metrics": m_va, "val": va}
            torch.save(plain_state_dict(ema), out / "best.pt")

    # ── 5. 최고 Epoch의 Val 예측 저장 (오분류 분석용) ──
    va = best["val"]
    pred = va_df.reset_index(drop=True).iloc[va["idx"]][["image_id", "target_id", "exercise", "person_id", "clip_id", "camera"]].copy()
    pred["pred_id"], pred["correct"], pred["confidence"] = va["pred"], pred.target_id.values == va["pred"], va["prob"].max(1)
    pred.to_csv(out / "val_predictions.csv", index=False, encoding="utf-8-sig")

    # ── 6. 과적합 점검: 저장된 가중치로 Train을 증강·Mixup 없이 다시 평가 → 과적합 격차 = Train F1 − Val F1
    #    (0.05 미만 양호, 0.05~0.10 약한 과적합, 0.10 이상 과적합) ──
    bm = load_plain_resnet18(out / "best.pt", device)
    trb = run_epoch(bm, trc_loader, criterion, device)
    train_f1 = compute_metrics(trb["y"], trb["pred"])["macro_f1"]
    hist = pd.DataFrame(history)
    summary = {"best_epoch": best["epoch"], "val_macro_f1": best_f1, "val_macro_f1_last5": float(hist.val_macro_f1.iloc[-5:].mean()),
               "val_accuracy": best["metrics"]["accuracy"], "val_correct": int(pred.correct.sum()), "val_total": len(pred),
               "train_macro_f1_clean": train_f1, "overfit_gap": train_f1 - best_f1, "minutes": (time.perf_counter() - t0) / 60,
               **{k: v for k, v in best["metrics"].items() if "/" in k},
               "config": cfg.to_dict(), "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "finished_at": datetime.now().isoformat(timespec="seconds")}
    # ── 7. 요약·학습 곡선 저장 ──
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_curves(hist, best["epoch"], out / "learning_curves.png")
    print(f"[완료] 최고 Val Macro F1 {best_f1:.4f} (ep {best['epoch']}) | 마지막 5 평균 {summary['val_macro_f1_last5']:.4f} "
          f"| 정답 {summary['val_correct']:,}/{summary['val_total']:,} | Train(재평가) {train_f1:.4f} → 과적합 격차 {train_f1 - best_f1:.3f} "
          f"| {summary['minutes']:.1f}분")
    for c in ["바벨 로우", "바벨 데드리프트"]:   # 가장 헷갈리는 두 클래스
        print(f"  {c}: F1 {summary[f'f1/{c}']:.3f} (Recall {summary[f'recall/{c}']:.3f} / Precision {summary[f'precision/{c}']:.3f})")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="최종 모델 Z4 학습")
    ap.add_argument("--data-dir", default="../fitness_re_dataset", help="metadata.csv와 images/가 있는 정제 데이터 폴더")
    ap.add_argument("--out", default="results_z4")
    ap.add_argument("--workers", type=int, default=8, help="DataLoader worker 수 (메모리 오류가 나면 2~4)")
    a = ap.parse_args()
    train(Path(a.data_dir), Path(a.out), a.workers)
