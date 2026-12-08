"""ResNet18 Full Fine-tuning + fc 앞 Dropout. 학습률은 새 분류층(fc)과 백본을 나눠 줌."""

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from z4.config import NUM_CLASSES, Z4


def build_model(cfg=Z4, pretrained: bool = True):
    """(model, optimizer param groups). fc는 cfg.lr_head, 사전학습 백본은 cfg.lr_backbone."""
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    # ImageNet 1000클래스 분류층을 12클래스용으로 교체 (새로 초기화)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    # 학습률을 다르게 주기 위해 파라미터를 fc(head)와 나머지(backbone)로 나눔. Full FT라 모두 학습
    head = list(model.fc.parameters())
    body = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    groups = [{"params": head, "lr": cfg.lr_head}, {"params": body, "lr": cfg.lr_backbone}]
    # Dropout을 fc 앞에 끼움. 파라미터 객체는 그대로라 위에서 만든 학습률 그룹이 유지됨
    if cfg.dropout > 0:
        model.fc = nn.Sequential(nn.Dropout(cfg.dropout), model.fc)
    return model, groups


def build_ema(model, cfg=Z4):
    """매 step 가중치 지수이동평균(EMA). BatchNorm 통계도 함께 평균 (use_buffers=True).
    EMA 가중치 = decay × 이전 EMA + (1 − decay) × 방금 학습된 가중치 → 흔들림이 줄어든 '평균 모델'."""
    return torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg.ema_decay),
                                               use_buffers=True)


def plain_state_dict(model) -> dict:
    """Dropout 래퍼·EMA 래퍼를 벗겨 일반 ResNet18 키(fc.weight, fc.bias)로 저장 → load_plain_resnet18로 바로 불러올 수 있음."""
    m = model.module if hasattr(model, "module") else model   # EMA(AveragedModel)면 안쪽 모델
    return {k.replace("fc.1.", "fc."): v for k, v in m.state_dict().items()}   # Sequential(Dropout, Linear)의 fc.1 → fc


def load_plain_resnet18(path, device="cpu"):
    """저장된 가중치 → 평가용 ResNet18 (Dropout은 평가 때 동작하지 않으므로 없어도 같은 결과)."""
    m = resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.to(device).eval()
