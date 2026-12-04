"""
app.py - GPU 성능 예측 CLI 프로그램 (train.py가 만든 model.joblib을 불러와 사용)

세부 기능
  1. GPU 성능(FP32 GFLOPS) 예측
  2. 전력 효율(GFLOPS/W) 판정: 우수 / 보통 / 낮음
  3. 두 GPU 비교: 예측 성능 + 월 전기요금 + 전기요금 대비 성능

실행: python train.py 로 model.joblib을 먼저 만든 뒤 -> python app.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"

DEFAULT_RATE = 200.0  # 전기요금 기본값(원/kWh). 실행 중 직접 바꿔 입력할 수 있음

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


def monthly_cost(tdp_w, hours_per_day, days, rate):
    """월 전기요금(원) = TDP(kW) x 하루 사용시간 x 일수 x kWh당 요금"""
    return tdp_w / 1000 * hours_per_day * days * rate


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
# 세부 기능 3: 두 GPU 비교 (성능 + 전기요금 + 전기요금 대비 성능)
# ---------------------------------------------------------------------------
def feature_compare(bundle):
    spec_a = ask_gpu(bundle, "GPU A")
    spec_b = ask_gpu(bundle, "GPU B")

    print("\n[사용 조건]")
    hours = read_number("  하루 사용 시간(시간, 최대 24): ", max_value=24)
    days = read_number("  한 달 사용 일수(일, 최대 31): ", max_value=31)
    rate_text = input(f"  전기요금(원/kWh, 엔터=기본값 {DEFAULT_RATE:g}): ").strip()
    rate = float(rate_text) if rate_text.replace(".", "", 1).isdigit() else DEFAULT_RATE

    result = {}
    for name, spec in (("A", spec_a), ("B", spec_b)):
        gflops = predict_gflops(bundle, spec)
        cost = monthly_cost(spec["TDP"], hours, days, rate)
        result[name] = {
            "gflops": gflops,
            "cost": cost,
            "per_1000won": gflops / (cost / 1000),  # 전기요금 1,000원당 성능
        }

    a, b = result["A"], result["B"]
    print("\n=== 비교 결과 ===")
    print(f"{'':<22}{'GPU A':>14}{'GPU B':>14}")
    print(f"{'예상 성능(GFLOPS)':<20}{a['gflops']:>14,.1f}{b['gflops']:>14,.1f}")
    print(f"{'월 전기요금(원)':<21}{a['cost']:>14,.0f}{b['cost']:>14,.0f}")
    print(f"{'1,000원당 성능':<22}{a['per_1000won']:>14,.1f}{b['per_1000won']:>14,.1f}")

    perf_diff = (b["gflops"] - a["gflops"]) / a["gflops"] * 100
    cost_diff = b["cost"] - a["cost"]
    print(f"\nGPU B는 A보다 성능이 {perf_diff:+.1f}%, 월 전기요금이 {cost_diff:+,.0f}원 차이납니다.")
    better = "A" if a["per_1000won"] > b["per_1000won"] else "B"
    print(f"전기요금 대비 성능은 GPU {better}가 더 좋습니다.")
    print("※ 전기요금은 TDP를 최대 소비전력으로 가정한 값이라 실제보다 높게 계산될 수 있어요.")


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

    menu = {"1": feature_predict, "2": feature_efficiency, "3": feature_compare}
    while True:
        print("\n1. GPU 성능 예측\n2. 전력 효율 판정\n3. 두 GPU 비교(성능/전기요금)\n0. 종료")
        choice = input("메뉴 선택: ").strip()
        if choice == "0":
            print("종료합니다.")
            break
        if choice in menu:
            menu[choice](bundle)
        else:
            print("0~3 중에서 선택해 주세요.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n종료합니다.")