"""
train.py - GPU 연산 성능(FP32 GFLOPS) 예측 모델 생성 코드

흐름: 데이터 로드 -> 전처리 -> 학습/테스트 분리 -> 알고리즘 비교(교차검증)
      -> 하이퍼파라미터 튜닝(GridSearchCV) -> 테스트 평가(R2 >= 0.8 확인) -> joblib 저장

데이터셋: JetBrains Datalore GPU 사양 데이터 (gpus_v2.csv, NVIDIA/AMD GPU 497종)
출처: JetBrains Datalore team, "We Analyzed 495 AMD Radeon and Nvidia GPU Specifications
      and Shared the Dataset with Everyone" (blog.jetbrains.com, 2020-12-07)
실행: python train.py  (같은 폴더에 gpus_v2.csv 가 있어야 함)
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# 1. 설정 (파일 위치 기준 경로)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "gpus_v2.csv"
MODEL_PATH = BASE_DIR / "model.joblib"

RANDOM_STATE = 42
TARGET_R2 = 0.80

TARGET = "GFLOPS"  # 예측 대상: FP32 연산 성능(GFLOPS)
# 값 범위가 매우 넓어 로그 변환이 필요한 숫자 변수
SKEWED_COLS = ["Transistors (mln)", "Die size", "Memory size", "Memory speed", "TDP"]
PLAIN_COLS = ["Year", "Fab"]
CAT_COLS = ["Manufacturer", "Class"]
FEATURES = PLAIN_COLS + SKEWED_COLS + CAT_COLS  # Name은 식별자라 제외


# ---------------------------------------------------------------------------
# 2. 데이터 로드 및 전처리
# ---------------------------------------------------------------------------
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} 파일이 없습니다. CSV를 train.py와 같은 폴더에 두세요.")
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]
    print(f"[데이터] {DATA_PATH.name}: {df.shape[0]}행 x {df.shape[1]}열")

    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise KeyError(f"필요한 컬럼이 없습니다: {missing}\n현재 컬럼: {list(df.columns)}")

    before = len(df)
    df = df.drop_duplicates()
    df = df.dropna(subset=FEATURES + [TARGET])
    df = df[df[TARGET] > 0]
    print(f"[전처리] 중복/결측/비정상 제거: {before}행 -> {len(df)}행")
    print("[등급 분포]", df["Class"].value_counts().to_dict())
    print(f"[GFLOPS] 최소 {df[TARGET].min():.0f} / 중앙값 {df[TARGET].median():.0f} / 최대 {df[TARGET].max():.0f}")
    return df


# ---------------------------------------------------------------------------
# 3. 후보 모델 / 튜닝 그리드
# ---------------------------------------------------------------------------
def make_estimator(model):
    """로그변환+스케일링, 원-핫 인코딩 -> 모델. 타깃(GFLOPS)도 로그 변환해서 학습 후 원래 단위로 복원."""
    prep = ColumnTransformer(
        [
            (
                "skewed",
                Pipeline(
                    [
                        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                        ("scale", StandardScaler()),
                    ]
                ),
                SKEWED_COLS,
            ),
            ("plain", StandardScaler(), PLAIN_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ]
    )
    pipe = Pipeline([("prep", prep), ("model", model)])
    return TransformedTargetRegressor(
        regressor=pipe, func=np.log1p, inverse_func=np.expm1, check_inverse=False
    )


def get_candidates():
    return {
        "Ridge": Ridge(),
        "KNN": KNeighborsRegressor(),
        "RandomForest": RandomForestRegressor(random_state=RANDOM_STATE),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


PARAM_GRIDS = {
    "Ridge": {"regressor__model__alpha": [0.01, 0.1, 1, 10, 100]},
    "KNN": {
        "regressor__model__n_neighbors": [3, 5, 7, 9],
        "regressor__model__weights": ["uniform", "distance"],
    },
    "RandomForest": {
        "regressor__model__n_estimators": [200, 400],
        "regressor__model__max_depth": [None, 8, 16],
        "regressor__model__min_samples_leaf": [1, 2, 4],
    },
    "GradientBoosting": {
        "regressor__model__n_estimators": [100, 300],
        "regressor__model__learning_rate": [0.03, 0.1],
        "regressor__model__max_depth": [2, 3, 4],
        "regressor__model__subsample": [0.8, 1.0],
    },
}


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# ---------------------------------------------------------------------------
# 4. 메인
# ---------------------------------------------------------------------------
def main():
    df = load_data()
    X, y = df[FEATURES], df[TARGET]

    # 테스트 데이터는 마지막 평가 때까지 건드리지 않는다
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=df["Class"]
    )
    print(f"[분리] 학습 {len(X_train)}개 / 테스트 {len(X_test)}개")

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # (1) 알고리즘 비교: 학습 데이터 안에서 교차검증
    print("\n=== 알고리즘 비교 (5-fold 교차검증, 학습 데이터) ===")
    rows = []
    for name, model in get_candidates().items():
        scores = cross_validate(
            make_estimator(model),
            X_train,
            y_train,
            cv=cv,
            scoring={
                "r2": "r2",
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error",
            },
        )
        rows.append(
            {
                "model": name,
                "R2": scores["test_r2"].mean(),
                "RMSE": -scores["test_rmse"].mean(),
                "MAE": -scores["test_mae"].mean(),
            }
        )
    result = pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)
    print(result.round(4).to_string(index=False))

    best_name = result.loc[0, "model"]
    print(f"\n[선정] 교차검증 R2 기준 최고 모델: {best_name}")

    # (2) 하이퍼파라미터 튜닝: 학습 데이터 안에서 교차검증
    print("\n=== 하이퍼파라미터 튜닝 (GridSearchCV) ===")
    search = GridSearchCV(
        make_estimator(get_candidates()[best_name]),
        PARAM_GRIDS[best_name],
        cv=cv,
        scoring="r2",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print("최적 파라미터:", search.best_params_)
    print(f"튜닝 후 교차검증 R2: {search.best_score_:.4f}")
    final_model = search.best_estimator_

    # (3) 최종 평가: 테스트 데이터로 단 한 번
    pred = final_model.predict(X_test)
    test_r2 = r2_score(y_test, pred)
    test_rmse = rmse(y_test, pred)
    test_mae = mean_absolute_error(y_test, pred)
    print("\n=== 최종 평가 (테스트 데이터) ===")
    print(f"R2   : {test_r2:.4f}")
    print(f"RMSE : {test_rmse:.2f} GFLOPS")
    print(f"MAE  : {test_mae:.2f} GFLOPS")
    if test_r2 >= TARGET_R2:
        print(f"-> 목표 R2 {TARGET_R2:.0%} 이상 달성")
    else:
        print(f"-> 목표 R2 {TARGET_R2:.0%} 미달: 변수/전처리/모델을 다시 검토하세요.")

    # (4) 저장: 모델 + app에서 필요한 정보를 함께 묶어서 저장
    bundle = {
        "model": final_model,
        "features": FEATURES,
        "target": TARGET,
        "categories": {c: sorted(df[c].unique().tolist()) for c in CAT_COLS},
        "feature_stats": df[PLAIN_COLS + SKEWED_COLS].describe().loc[["min", "50%", "max"]].to_dict(),
        "efficiency_ref": (df[TARGET] / df["TDP"]).round(4).tolist(),  # app의 효율 판정 기준(GFLOPS/W)
        "best_model_name": best_name,
        "best_params": search.best_params_,
        "metrics": {"r2": test_r2, "rmse": test_rmse, "mae": test_mae},
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"\n[저장] {MODEL_PATH}")


if __name__ == "__main__":
    main()