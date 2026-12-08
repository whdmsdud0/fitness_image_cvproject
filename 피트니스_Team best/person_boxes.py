"""사람 박스 검출·저장. 정답 라벨을 쓰지 않는 전처리라 모든 분할에 같은 규칙을 씁니다.

    python -m z4.person_boxes --data-dir ../fitness_re_dataset --out results_z4

규칙: Faster R-CNN ResNet50-FPN(COCO)의 'person' 중 점수 > 0.7, 여러 명이면 면적이 가장 큰 사람 = 운동하는 사람.
결과: <out>/person_boxes.csv (중간에 멈춰도 다시 실행하면 이어서)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor

from z4.config import Z4

# 저장 열: 박스 좌표(x1, y1, x2, y2), 검출 점수, 점수 기준을 넘은 사람 수
COLS = ["image_id", "x1", "y1", "x2", "y2", "score", "n_people"]


class _Images(Dataset):
    """검출용: 원본 이미지를 텐서로만 바꿈 (크기 변경·정규화 없음, 검출기가 내부에서 처리)."""

    def __init__(self, df, data_dir):
        self.ids = df.image_id.tolist()
        self.paths = [str(Path(data_dir) / p) for p in df.image_path]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return to_tensor(Image.open(self.paths[i]).convert("RGB")), self.ids[i]


def _collate(batch):
    """검출기는 이미지 리스트를 받으므로 텐서로 쌓지 않고 튜플로 묶음 (Windows에서도 피클 가능하게 모듈 함수로)."""
    return tuple(zip(*batch))


def detect(df: pd.DataFrame, data_dir: Path, out_csv: Path, device, batch: int = 8, workers: int = 2) -> None:
    """df 이미지 중 아직 박스가 없는 것만 검출해 out_csv에 이어서 저장."""
    done = pd.read_csv(out_csv, encoding="utf-8-sig") if out_csv.exists() else pd.DataFrame(columns=COLS)
    todo = df[~df.image_id.isin(done.image_id)]
    print(f"사람 박스: 필요 {len(df):,} | 완료 {len(done):,} | 남음 {len(todo):,} → {out_csv}")
    if todo.empty:
        return
    det = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT).to(device).eval()
    loader = DataLoader(_Images(todo, data_dir), batch_size=batch, num_workers=workers, collate_fn=_collate)
    rows = done.to_dict("records")
    with torch.no_grad():
        for k, (imgs, ids) in enumerate(loader, 1):
            for o, iid in zip(det([im.to(device) for im in imgs]), ids):
                # COCO 라벨 1 = person, 점수 기준 이상만
                keep = (o["labels"] == 1) & (o["scores"] > Z4.person_score)
                b, s = o["boxes"][keep].cpu(), o["scores"][keep].cpu()
                if len(b) == 0:   # 사람 미검출 → 학습·평가 때 원본 그대로 사용
                    rows.append({"image_id": iid, "x1": np.nan, "y1": np.nan, "x2": np.nan, "y2": np.nan, "score": np.nan, "n_people": 0})
                    continue
                # 여러 명이면 면적이 가장 큰 사람 = 운동하는 사람
                j = int(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).argmax())
                x1, y1, x2, y2 = b[j].tolist()
                rows.append({"image_id": iid, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": float(s[j]), "n_people": int(len(b))})
            # 50배치마다·마지막에 저장 → 중간에 멈춰도 이어서 실행 가능
            if k % 50 == 0 or k == len(loader):
                pd.DataFrame(rows, columns=COLS).to_csv(out_csv, index=False, encoding="utf-8-sig")
                print(f"  {len(rows) - len(done):,}/{len(todo):,}", flush=True)
    del det   # 검출기 메모리 해제 (이어서 학습할 때 GPU 메모리 확보)
    if device.type == "cuda":
        torch.cuda.empty_cache()


def load_boxes(csv: Path) -> dict:
    """{image_id: (x1, y1, x2, y2) 또는 None(미검출)}."""
    b = pd.read_csv(csv, encoding="utf-8-sig")
    return {r.image_id: (None if pd.isna(r.x1) else (r.x1, r.y1, r.x2, r.y2)) for r in b.itertuples()}


def ensure_boxes(meta: pd.DataFrame, data_dir: Path, out_dir: Path, device, splits=("train", "val")) -> dict:
    """필요한 분할의 박스가 없으면 검출해 채우고, {image_id: 박스 또는 None}을 돌려줌."""
    out_csv = Path(out_dir) / "person_boxes.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    detect(meta[meta.split.isin(splits)], data_dir, out_csv, device)
    boxes = load_boxes(out_csv)
    n_none = sum(boxes.get(i) is None for i in meta[meta.split.isin(splits)].image_id)
    print(f"사람 미검출 {n_none}장 (미검출이면 원본 그대로 사용)")
    return boxes


if __name__ == "__main__":
    # 박스만 미리 만들어 둘 때: python -m z4.person_boxes --data-dir ... --out ...
    from z4.data import load_metadata
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="../fitness_re_dataset")
    ap.add_argument("--out", default="results_z4")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensure_boxes(load_metadata(Path(a.data_dir)), Path(a.data_dir), Path(a.out), dev, tuple(a.splits))
