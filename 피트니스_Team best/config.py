"""Z4 학습 설정 한곳에 모음. 값을 바꾸면 Z4가 아닌 다른 모델이 됩니다."""

from dataclasses import asdict, dataclass

# 12개 운동 클래스. 리스트 순서 = 정답 번호(target_id) 0~11
CLASS_NAMES = ["Y - Exercise", "니푸쉬업", "덤벨 벤트오버 로우", "딥스", "라잉 레그 레이즈", "랫풀 다운",
               "로잉머신", "바벨 데드리프트", "바벨 런지", "바벨 로우", "바이시클 크런치", "케이블 크런치"]
NUM_CLASSES = len(CLASS_NAMES)

# ImageNet 사전학습 모델과 같은 기준으로 정규화 (채널별 평균·표준편차)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PAD_RGB = (124, 116, 104)   # 패딩 색 = ImageNet 평균색 (정규화 후 0 근처)


@dataclass(frozen=True)   # frozen: 실행 중에 실수로 값이 바뀌지 않게
class Z4Config:
    # ── 전처리 ──
    person_score: float = 0.7     # 사람 검출 점수 기준 (Faster R-CNN, COCO person)
    person_margin: float = 0.3    # 사람 박스 가로·세로 여백 비율 (기구·팔다리가 잘리지 않게)
    img_size: int = 320           # 비율 유지 정사각형 패딩 크기
    # ── 증강 (Train만, 모든 클래스, Epoch마다 새로 적용) ──
    hflip: float = 0.5            # 좌우반전 확률
    translate: float = 0.05       # 가로·세로 이동 범위 (±5%)
    scale: tuple = (0.9, 1.1)     # 크기 변화 범위
    brightness: float = 0.2       # 밝기 변화 (±20%)
    contrast: float = 0.2         # 대비 변화 (±20%)
    # ── 학습 ──
    epochs: int = 20              # 조기 종료 없음, Val Macro F1 최고 Epoch 저장
    batch_size: int = 32
    lr_head: float = 1e-3         # 새 분류층(fc): 처음부터 배우므로 크게
    lr_backbone: float = 1e-4     # ImageNet 사전학습 백본: 이미 배운 특징을 크게 흔들지 않게 작게
    weight_decay: float = 1e-4    # AdamW 가중치 감쇠
    dropout: float = 0.3          # fc 바로 앞 Dropout
    mixup_alpha: float = 0.4      # Mixup 섞는 비율 λ ~ Beta(α, α)
    ema_decay: float = 0.999      # EMA: 매 step 새 가중치 0.1% 반영 (≈ 최근 1,000 step ≈ 약 4 Epoch 평균)
    seed: int = 42                # 재현용 seed (팀 기본)

    def to_dict(self):
        """summary.json에 기록하기 위한 dict 변환."""
        return asdict(self)


# 프로젝트 전체에서 쓰는 기본 설정
Z4 = Z4Config()
