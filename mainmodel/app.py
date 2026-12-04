"""
app.py - GPU 성능 예측 CLI 프로그램 (train.py가 만든 model.joblib을 불러와 사용)

세부 기능
  1. GPU 성능(FP32 GFLOPS) 예측
  2. 전력 효율(GFLOPS/W) 판정: 우수 / 보통 / 낮음

실행: python train.py 로 model.joblib을 먼저 만든 뒤 -> python app.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"

LABELS = {
    "Year": "출시 연도",
    "Fab": "공정(nm)",
    "Transistors (mln)": "트랜지스터 수(백만 개)",
    "Die size": "다이 크기(mm²)",
    "Memory size": "메모리 용량(MB)",
    "Memory speed": "메모리 속도(GB/s)",
    "TDP": "TDP(W)",
}
CAT_LABELS = {"Manufacturer": "제조사", "Class": "등급"}


# ---------------------------------------------------------------------------
# 모델 불러오기 / 입력 도우미
# ---------------------------------------------------------------------------
def load_bundle():
    if not MODEL_PATH.exists():
        print(f"model.joblib 이 없습니다. 먼저 'python train.py'를 실행하세요.\n({MODEL_PATH})")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


def read_number(prompt, min_value=0.0, max_value=None):
    """양의 숫자를 입력받는다. 잘못된 입력이면 다시 묻는다."""
    while True:
        text = input(prompt).strip().replace(",", "")
        try:
            value = float(text)
        except ValueError:
            print("  숫자로 입력해 주세요.")
            continue
        if value <= min_value or (max_value is not None and value > max_value):
            print(f"  {min_value}보다 크고" + (f" {max_value} 이하인" if max_value else "") + " 값을 입력해 주세요.")
            continue
        return value


def read_choice(prompt, options):
    """번호로 항목을 선택한다."""
    for i, opt in enumerate(options, 1):
        print(f"    {i}. {opt}")
    while True:
        text = input(prompt).strip()
        if text.isdigit() and 1 <= int(text) <= len(options):
            return options[int(text) - 1]
        print("  목록의 번호를 입력해 주세요.")


def ask_gpu(bundle, title):
    """GPU 사양 하나를 입력받아 {컬럼명: 값} 딕셔너리로 반환한다."""
    print(f"\n[{title}] 사양을 입력하세요.")
    spec = {}
    for col in bundle["features"]:
        if col in bundle["categories"]:
            print(f"  {CAT_LABELS.get(col, col)}:")
            spec[col] = read_choice("  번호 선택: ", bundle["categories"][col])
        else:
            stat = bundle["feature_stats"][col]
            lo, hi = stat["min"], stat["max"]
            value = read_number(f"  {LABELS.get(col, col)} (학습 범위 {lo:g}~{hi:g}): ")
            if not lo <= value <= hi:
                print("  ※ 학습 데이터 범위를 벗어난 값이라 예측이 부정확할 수 있어요.")
            spec[col] = value
    return spec


def predict_gflops(bundle, spec):
    row = pd.DataFrame([spec], columns=bundle["features"])
    return float(bundle["model"].predict(row)[0])


# ---------------------------------------------------------------------------
# 세부 기능 1: 성능 예측
# ---------------------------------------------------------------------------
def feature_predict(bundle):
    spec = ask_gpu(bundle, "성능 예측")
    gflops = predict_gflops(bundle, spec)
    print("\n=== 예측 결과 ===")
    print(f"예상 FP32 성능: {gflops:,.1f} GFLOPS ({gflops / 1000:,.2f} TFLOPS)")


# ---------------------------------------------------------------------------
# 세부 기능 2: 전력 효율 판정
# ---------------------------------------------------------------------------
def feature_efficiency(bundle):
    spec = ask_gpu(bundle, "전력 효율 판정")
    gflops = predict_gflops(bundle, spec)
    efficiency = gflops / spec["TDP"]

    ref = np.array(bundle["efficiency_ref"])
    percentile = float((ref < efficiency).mean() * 100)
    if percentile >= 75:
        grade = "우수"
    elif percentile >= 25:
        grade = "보통"
    else:
        grade = "낮음"

    print("\n=== 판정 결과 ===")
    print(f"예상 성능     : {gflops:,.1f} GFLOPS")
    print(f"전력 효율     : {efficiency:,.2f} GFLOPS/W")
    print(f"데이터셋 중앙값: {np.median(ref):,.2f} GFLOPS/W")
    print(f"효율 순위     : 상위 {100 - percentile:.0f}% -> [{grade}]")


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------
def main():
    bundle = load_bundle()
    m = bundle["metrics"]
    print("=" * 50)
    print(" GPU 성능 예측 서비스")
    print(f" 모델: {bundle['best_model_name']} (테스트 R2 = {m['r2']:.3f})")
    print("=" * 50)

    menu = {"1": feature_predict, "2": feature_efficiency}
    while True:
        print("\n1. GPU 성능 예측\n2. 전력 효율 판정\n0. 종료")
        choice = input("메뉴 선택: ").strip()
        if choice == "0":
            print("종료합니다.")
            break
        if choice in menu:
            menu[choice](bundle)
        else:
            print("0~2 중에서 선택해 주세요.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n종료합니다.")
