"""학습·평가 1 Epoch, 지표 계산, 재현성 설정."""

import os
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from z4.config import CLASS_NAMES, NUM_CLASSES


def set_seed(seed: int) -> None:
    """같은 seed면 같은 결과가 나오도록 난수·cuDNN을 고정 (GPU 연산 특성상 아주 작은 차이는 남을 수 있음)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)   # 결정적 연산이 없는 경우 경고만


def compute_metrics(y_true, y_pred) -> dict:
    """Accuracy, Macro F1(주 지표: 12개 클래스 F1의 단순 평균), 클래스별 F1·Recall·Precision."""
    labels = list(range(NUM_CLASSES))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out = {"accuracy": accuracy_score(y_true, y_pred),
           "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)}
    for i, n in enumerate(CLASS_NAMES):
        out[f"f1/{n}"], out[f"recall/{n}"], out[f"precision/{n}"] = float(f[i]), float(r[i]), float(p[i])
    return out


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, mixup_alpha=0.0, ema=None) -> dict:
    """optimizer가 있으면 1 Epoch 학습(Mixup·EMA 적용), 없으면 평가. 예측·확률을 돌려줌."""
    train = optimizer is not None
    model.train(train)   # 학습: Dropout·BatchNorm 학습 모드 / 평가: 고정
    tot, ys, ps, probs, idxs = 0.0, [], [], [], []
    with torch.set_grad_enabled(train):   # 평가 때는 기울기 계산 생략
        for x, y, idx in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            lam = 1.0
            if train and mixup_alpha > 0:   # Mixup: 두 이미지를 lam:(1-lam)로 섞고 손실도 같은 비율로
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(x.size(0), device=x.device)          # 섞을 짝 (배치 안에서 무작위)
                x, y_b = lam * x + (1 - lam) * x[perm], y[perm]
            # AMP: GPU에서 float16으로 계산해 속도·메모리 절약
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y) if lam == 1.0 else lam * criterion(logits, y) + (1 - lam) * criterion(logits, y_b)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()   # float16 기울기가 0으로 사라지지 않게 loss를 키워서 역전파
                scaler.step(optimizer)
                scaler.update()
                if ema is not None:             # 가중치가 바뀔 때마다(매 step) EMA 갱신
                    ema.update_parameters(model)
            tot += loss.item() * len(y)
            # 주의: Mixup 학습 중 예측은 섞인 이미지 기준이고 정답은 첫 번째 이미지 라벨(y)과만 비교됨
            ys.append(y.cpu()); ps.append(logits.argmax(1).cpu()); idxs.append(idx)
            if not train:
                probs.append(torch.softmax(logits.float(), 1).cpu())   # 클래스별 확률 (확신도 분석용)
    y = torch.cat(ys).numpy()
    return {"loss": tot / len(y), "y": y, "pred": torch.cat(ps).numpy(), "idx": torch.cat(idxs).numpy(),
            "prob": torch.cat(probs).numpy() if probs else None}


def predict(model, loader, device) -> dict:
    """평가 전용 (학습 없이 예측만)."""
    return run_epoch(model, loader, nn.CrossEntropyLoss(), device)
