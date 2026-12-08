{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "a7c821df",
   "metadata": {},
   "source": [
    "# 최종 모델 Z4 — 학습·평가 (모듈 버전)\n",
    "\n",
    "이 노트북은 `z4/` 모듈을 불러와 실행만 합니다. 코드와 설정은 `z4/` 폴더에 있습니다 (설명은 README.md).\n",
    "- 학습: 약 10~15분 (RTX 5060 Laptop, 사람 박스 검출 포함)\n",
    "- Test 평가는 최종 모델 확정 뒤 한 번만 (맨 아래 칸, 기본은 꺼져 있음)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "215b68bc",
   "metadata": {},
   "outputs": [],
   "source": [
    "from pathlib import Path\n",
    "\n",
    "DATA_DIR = Path(\"../fitness_re_dataset\")   # metadata.csv와 images/가 있는 정제 데이터 폴더\n",
    "OUT = Path(\"results_z4\")\n",
    "WORKERS = 8                                # 메모리 오류가 나면 2~4\n",
    "\n",
    "from z4.config import Z4\n",
    "print(Z4)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "35060b76",
   "metadata": {},
   "outputs": [],
   "source": [
    "from z4.train import train\n",
    "\n",
    "summary = train(DATA_DIR, OUT, WORKERS)    # 결과가 이미 있어도 다시 학습합니다"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "01f6c890",
   "metadata": {},
   "outputs": [],
   "source": [
    "from IPython.display import Image, display\n",
    "display(Image(filename=str(OUT / \"learning_curves.png\")))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "061f46f1",
   "metadata": {},
   "outputs": [],
   "source": [
    "from z4.evaluate import evaluate\n",
    "\n",
    "val_summary = evaluate(DATA_DIR, OUT, \"val\")\n",
    "display(Image(filename=str(OUT / \"val_confusion.png\")))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "924d00d7",
   "metadata": {},
   "outputs": [],
   "source": [
    "RUN_TEST = False   # 최종 모델 확정 뒤 한 번만 True로 (결과 저장, 다시 실행하면 읽기만 함)\n",
    "if RUN_TEST:\n",
    "    test_summary = evaluate(DATA_DIR, OUT, \"test\")\n",
    "    display(Image(filename=str(OUT / \"test_confusion.png\")))"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "name": "python3"
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
