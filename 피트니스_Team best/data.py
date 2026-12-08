"""데이터 불러오기·점검, 사람 크롭, 변환(증강·패딩·정규화), Dataset, DataLoader."""

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from z4.config import IMAGENET_MEAN, IMAGENET_STD, PAD_RGB, Z4


def load_metadata(data_dir: Path) -> pd.DataFrame:
    """metadata.csv 읽기 → 이미지 파일이 없는 행 제외 → 사람·클립 분할 누수 점검."""
    meta = pd.read_csv(Path(data_dir) / "metadata.csv", encoding="utf-8-sig")
    # 메타데이터에는 있는데 실제 이미지 파일이 없는 행은 학습 중 오류가 나므로 미리 뺌
    exists = np.array([(Path(data_dir) / p).exists() for p in meta.image_path])
    if (~exists).any():
        print(f"이미지 파일이 없는 행 {(~exists).sum()}개 제외")
        meta = meta[exists].reset_index(drop=True)
    # 같은 사람·같은 영상 클립의 연속 프레임이 Train/Val/Test에 나뉘면 성능이 부풀려짐 → 있으면 중단
    for key in ["person_id", "clip_id"]:
        n_split = meta.groupby(key)["split"].nunique()
        if (n_split > 1).any():
            raise AssertionError(f"{key}가 여러 분할에 걸쳐 있습니다: {list(n_split[n_split > 1].index[:5])}")
    return meta


def crop_person(img: Image.Image, box, margin: float = Z4.person_margin) -> Image.Image:
    """사람 박스에 margin 비율 여백을 붙여 자름. 박스가 없으면(미검출) 원본 그대로."""
    if box is None:
        return img
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    # 여백을 붙이되 이미지 밖으로 나가지 않게 0 ~ 가로/세로 크기로 자름
    return img.crop((max(0, round(x1 - w * margin)), max(0, round(y1 - h * margin)),
                     min(img.width, round(x2 + w * margin)), min(img.height, round(y2 + h * margin))))


class Letterbox:
    """비율을 유지해 긴 변을 size에 맞추고 남는 곳은 평균색으로 채워 정사각형으로.
    (그냥 늘려서 맞추면 사람 형태가 찌그러지므로)"""

    def __init__(self, size: int):
        self.size = size

    def __call__(self, img):
        w, h = img.size
        s = self.size / max(w, h)                      # 긴 변 기준 배율
        nw, nh = round(w * s), round(h * s)
        canvas = Image.new("RGB", (self.size, self.size), PAD_RGB)
        # 줄인 이미지를 정사각형 캔버스 가운데에 붙임
        canvas.paste(img.resize((nw, nh), Image.Resampling.BILINEAR), ((self.size - nw) // 2, (self.size - nh) // 2))
        return canvas


def build_transforms(cfg=Z4):
    """(평가용, 학습용). 증강은 사람 크롭 뒤, 패딩 전에 적용."""
    # 공통 꼬리: 320 패딩 → 텐서 → ImageNet 정규화
    tail = [Letterbox(cfg.img_size), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    # 약한 증강: 매번 무작위 값을 새로 뽑아 같은 사진도 Epoch마다 조금씩 다르게 들어감
    aug = [T.RandomHorizontalFlip(cfg.hflip),
           T.RandomAffine(degrees=0, translate=(cfg.translate, cfg.translate), scale=cfg.scale, fill=PAD_RGB),
           T.ColorJitter(brightness=cfg.brightness, contrast=cfg.contrast)]
    return T.Compose(tail), T.Compose(aug + tail)


class FitnessDataset(Dataset):
    """이미지 → 사람 크롭 → 변환. (텐서, 정답, 행 번호)를 돌려줌.
    행 번호는 예측 결과를 원래 메타데이터(사람·클립 등)와 다시 연결할 때 씀."""

    def __init__(self, df: pd.DataFrame, data_dir: Path, boxes: dict, tf):
        self.df = df.reset_index(drop=True)
        self.paths = [str(Path(data_dir) / p) for p in self.df.image_path]
        self.labels = self.df.target_id.to_numpy(dtype=np.int64)
        self.boxes = [boxes.get(i) for i in self.df.image_id]   # 이미지별 사람 박스 (없으면 None)
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = crop_person(Image.open(self.paths[i]).convert("RGB"), self.boxes[i])
        return self.tf(img), int(self.labels[i]), i


def seed_worker(worker_id):
    """DataLoader worker마다 numpy·random seed를 고정 (증강 재현용)."""
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def make_loader(ds, shuffle: bool, workers: int, cfg=Z4):
    """seed를 고정한 DataLoader. persistent_workers: Epoch마다 worker를 새로 띄우지 않아 빠름."""
    g = torch.Generator()
    g.manual_seed(cfg.seed)   # 섞는 순서 고정
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker, generator=g,
                      persistent_workers=workers > 0)
