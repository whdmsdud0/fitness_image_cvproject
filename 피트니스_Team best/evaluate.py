"""저장된 Z4 가중치로 평가: 전체 성능, 클래스별 성능, 혼동행렬, 많이 틀린 조합.

    python -m z4.evaluate --data-dir ../fitness_re_dataset --out results_z4 --split val
    python -m z4.evaluate --data-dir ../fitness_re_dataset --out results_z4 --split test --i-confirm-final-test

Test는 최종 모델을 확정한 뒤 한 번만 평가합니다. 한 번 평가하면 결과를 저장하고, 다시 실행하면 저장된 결과를 읽기만 합니다.
결과: <out>/<split>_predictions.csv, <split>_per_class.csv, <split>_confusion.png, <split>_summary.json
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from z4.config import CLASS_NAMES, NUM_CLASSES, Z4
from z4.data import FitnessDataset, build_transforms, load_metadata, make_loader
from z4.engine import compute_metrics, predict
from z4.model import load_plain_resnet18
from z4.person_boxes import ensure_boxes
from z4.plots import plot_confusion

SHORT = [n.replace(" - ", "-") for n in CLASS_NAMES]


def evaluate(data_dir: Path, out: Path, split: str = "val", workers: int = 2) -> dict:
    """저장된 best.pt로 split(val/test)을 평가하고 결과 파일을 저장. 이미 결과가 있으면 다시 예측하지 않고 읽기만 함."""
    pred_csv = out / f"{split}_predictions.csv"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = load_metadata(data_dir)
    df = meta[meta.split == split].reset_index(drop=True)
    if pred_csv.exists():   # Test를 여러 번 평가하지 않도록, 결과가 있으면 재사용
        print(f"저장된 {split} 결과를 읽습니다 (재평가 없음): {pred_csv}")
        p = pd.read_csv(pred_csv, encoding="utf-8-sig")
    else:
        boxes = ensure_boxes(meta, data_dir, out, device, splits=(split,))   # 그 분할의 사람 박스 (없으면 검출)
        # 평가 입력: Val과 똑같이 사람 크롭 → 320 패딩, 증강 없음, 전체 이미지 1장
        loader = make_loader(FitnessDataset(df, data_dir, boxes, build_transforms(Z4)[0]), False, workers)
        r = predict(load_plain_resnet18(out / "best.pt", device), loader, device)
        p = df.iloc[r["idx"]][["image_id", "target_id", "exercise", "person_id", "clip_id", "camera"]].copy()
        p["pred_id"], p["correct"], p["confidence"] = r["pred"], p.target_id.values == r["pred"], r["prob"].max(1)
        p["evaluated_at"] = datetime.now().isoformat(timespec="seconds")
        p.to_csv(pred_csv, index=False, encoding="utf-8-sig")   # 평가 시각과 함께 저장

    # 전체 지표 + 클래스별 (맞춘 수 / 전체, Recall, Precision, F1)
    m = compute_metrics(p.target_id.to_numpy(), p.pred_id.to_numpy())
    pr, rc, f1, n = precision_recall_fscore_support(p.target_id, p.pred_id, labels=list(range(NUM_CLASSES)), zero_division=0)
    hit = p[p.correct].groupby("target_id").size().reindex(range(NUM_CLASSES), fill_value=0).to_numpy()
    per = pd.DataFrame({"맞춘 수": hit, "전체": n, "Recall": rc, "Precision": pr, "F1": f1}, index=CLASS_NAMES)
    per.to_csv(out / f"{split}_per_class.csv", encoding="utf-8-sig")
    # 혼동행렬 (행 = 정답, 열 = 예측) 그림
    cm = confusion_matrix(p.target_id, p.pred_id, labels=list(range(NUM_CLASSES)))
    plot_confusion(cm, SHORT, f"Z4 {split} · {int(p.correct.sum()):,} / {len(p):,}장 정답 (빨간 숫자 = 오분류)", out / f"{split}_confusion.png")
    # 많이 틀린 조합 상위 5개 (정답 → 예측)
    w = p[~p.correct]
    pairs = w.groupby(["target_id", "pred_id"]).size().sort_values(ascending=False).head(5)
    summary = {"split": split, "correct": int(p.correct.sum()), "total": len(p), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
               "top_errors": {f"{SHORT[a]} → {SHORT[b]}": int(k) for (a, b), k in pairs.items()},
               "evaluated_at": str(p.evaluated_at.iloc[0]) if "evaluated_at" in p else None}
    (out / f"{split}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[{split}] 정답 {summary['correct']:,} / {summary['total']:,} | Accuracy {m['accuracy']:.4f} | Macro F1 {m['macro_f1']:.4f}")
    print(per.round(3).to_string())
    print("많이 틀린 조합:", ", ".join(f"{k} {v}장" for k, v in summary["top_errors"].items()))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Z4 평가")
    ap.add_argument("--data-dir", default="../fitness_re_dataset")
    ap.add_argument("--out", default="results_z4", help="train.py의 결과 폴더 (best.pt가 있는 곳)")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--i-confirm-final-test", action="store_true", help="Test 평가 확인 (최종 모델 확정 뒤 1회)")
    a = ap.parse_args()
    # Test 확인 장치: 처음 Test를 평가할 때는 --i-confirm-final-test가 있어야 함
    if a.split == "test" and not a.i_confirm_final_test and not (Path(a.out) / "test_predictions.csv").exists():
        raise SystemExit("Test는 최종 모델 확정 뒤 한 번만 평가합니다. 확실하면 --i-confirm-final-test를 붙여 다시 실행하세요.")
    evaluate(Path(a.data_dir), Path(a.out), a.split, a.workers)
