"""MDR S-map 的各個建模步驟。

步驟依序是目標嵌入維度、CCM 特徵選擇、多視角隨機搜尋、S-map 加權距離與 logistic 模型。
每個步驟吃的表都是同一種格式:

- 第一欄是 pyEDM 要求的時間欄 TIME
- LAGGED_DIRECTION 欄不做正規化,只當作 logistic 的答案
- 其餘欄位已做 z-score 正規化,其中 TARGET 欄是 EDM 各步驟的目標
- 最後一列是要預測的那一天,其餘的列是 Library

pyEDM 以空白分隔欄位名,所以欄位名不能含空白。
"""

from collections.abc import Callable, Iterable
from typing import NamedTuple

import numpy as np
import pandas as pd
from pyEDM import CCM, ComputeError, Embed, Simplex
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

TIME = "Time"

# 目標是 Horizon 天前的 Forward Return。它在當天收盤後已經揭曉,所以能當作當天的特徵。
# EDM 的各步驟跑在這個連續量上,而不是只有 0 與 1 的 Direction
TARGET = "lagged_forward_return"
_TARGET_TODAY = f"{TARGET}(t-0)"

# Horizon 天前的 Direction,也就是正規化前的 TARGET 是否不低於 0。
# 正規化後的 TARGET 讀不出這個值,所以另外帶著這一欄
LAGGED_DIRECTION = "lagged_direction"

# 論文固定的亂數種子,用在多視角隨機搜尋。saga 每次 fit 也用同一個種子,
# 同一天的模型才不會因為前面算過幾天而不同
RANDOM_SEED = 87

# CCM 檢定的 Library 長度每隔幾列取一點,照 R 示範程式
_CCM_LIBRARY_STEP = 10

# saga 的迭代次數上限。sklearn 預設的 100 次在論文資料上常常不收斂。
# theta 大時權重集中在少數幾列,有少數候選組合即使上限再調高也不收斂。
# 所以上限不再往上調:這些組合的警告照常顯示,選出的那一組則要收斂
_MAX_ITER = 5000


class View(NamedTuple):
    """多視角隨機搜尋找到的一個 View。

    columns 是幾個延遲欄位的組合。Search 找到的 View,第一欄都是 TARGET 當天那一欄。
    rho 是用它做 Simplex、預測 TARGET 在 Horizon 天後的值時,預測與實際的相關係數。
    """

    rho: float
    columns: tuple[str, ...]


class ModelSettings(NamedTuple):
    """S-map 權重的 theta,以及彈性網路 logistic 的罰則強度與 L1 比例。

    penalty 以 glmnet 的 lambda 表示,fit 時才換算成 sklearn 的 C。
    """

    theta: float
    penalty: float
    l1_ratio: float


def target_embedding_dimension(
    data: pd.DataFrame, horizon: int, max_dimension: int
) -> int:
    """回傳 TARGET 的嵌入維度,從 2 試到 max_dimension。

    每一維以 Simplex 預測 TARGET 在 Horizon 天後的值,取 RMSE 最小的那一維;
    RMSE 相同時取較小的維度。這個維度就是 View 的欄位數。
    從 2 起試,View 除了 TARGET 當天那一欄,才至少有一欄是抽出來的。
    """
    return _lowest_rmse_dimension(
        lambda e: _simplex_scores(data, TARGET, TARGET, horizon, E=e)["RMSE"],
        max_dimension,
    )


def select_features(data: pd.DataFrame, horizon: int, max_dimension: int) -> list[str]:
    """以 CCM 挑出影響 TARGET 的特徵,順序與表的欄位順序相同。

    方向是以 TARGET 的流形 cross-map 到特徵。
    特徵影響 TARGET 的話,TARGET 的歷史會留下特徵的資訊。
    這時 Library 越長,由 TARGET 猜特徵就猜得越準。
    每個特徵先挑一個嵌入維度,在那一維下猜同一天的特徵值。
    rho 的負值先截到 0,下面三個條件都符合,這個特徵才入選:

    - rho 隨 Library 長度上升,也就是 Kendall tau 大於 0
    - 這個上升是顯著的,也就是雙尾檢定的 p 值小於 0.05
    - Library 用滿時的 rho 超過臨界值

    找鄰居時排除前後 Horizon 天。相隔不到 Horizon 天的兩天,TARGET 的狀態幾乎相同。
    變化慢的特徵只要抄前後幾天的值就猜得準,這與它是否影響 TARGET 無關。
    """
    library = data.iloc[:-1]
    n = len(library)
    # n 對資料算出的相關係數,在單尾 5% 顯著水準下的臨界值
    t = stats.t.ppf(0.95, n - 2)
    critical_rho = t / np.sqrt(n - 2 + t**2)

    selected = []
    for feature in library.columns[1:]:
        if feature in (TARGET, LAGGED_DIRECTION):
            continue
        dimension = _cross_map_dimension(library, feature, horizon, max_dimension)
        ccm = _cross_map(
            library,
            feature,
            horizon,
            dimension,
            time_offset=0,
            library_sizes=_ccm_library_sizes(n, dimension, horizon),
        )
        # 負的 rho 視為沒有關聯
        rho = ccm["rho"].clip(lower=0)
        trend = stats.kendalltau(ccm["LibSize"], rho)
        # rho 全為 0 時 tau 是 NaN,與任何數比較都是 False,所以不入選
        rising = trend.statistic > 0 and trend.pvalue < 0.05
        if rising and rho.iloc[-1] > critical_rho:
            selected.append(feature)
    return selected


def embed(
    data: pd.DataFrame,
    features: tuple[str, ...],
    max_lag: int,
    target_dimension: int,
) -> pd.DataFrame:
    """把特徵與 TARGET 展開成延遲欄位,丟掉延遲不足的開頭幾列。

    特徵與 TARGET 都展開成 max_lag 欄。View 除了 TARGET 當天那一欄,
    還要 target_dimension - 1 個其餘的延遲欄位。其餘的延遲欄位不夠時,
    TARGET 再往前多展開幾欄,補到剛好夠為止。

    回傳的表第一欄是時間欄,最後一欄是 LAGGED_DIRECTION,
    其餘欄名形如 `close(t-0)`、`close(t-1)`。
    """
    other_count = max_lag * (len(features) + 1) - 1
    target_lags = max_lag + max(0, target_dimension - 1 - other_count)
    parts = [Embed(dataFrame=data, E=target_lags, tau=-1, columns=TARGET)]
    if features:
        parts.insert(
            0, Embed(dataFrame=data, E=max_lag, tau=-1, columns=" ".join(features))
        )
    embedded = pd.concat(parts, axis=1)
    embedded.insert(0, TIME, data[TIME])
    embedded[LAGGED_DIRECTION] = data[LAGGED_DIRECTION]
    return embedded.dropna().reset_index(drop=True)


def random_views(
    embedded: pd.DataFrame,
    target_dimension: int,
    horizon: int,
    trials: int,
    top: int,
) -> tuple[View, ...]:
    """隨機抽 trials 個 View,回傳 rho 最高的 top 個。

    每個 View 有 target_dimension 欄:TARGET 當天那一欄,
    加上從其餘延遲欄位不放回地抽出的 target_dimension - 1 欄。
    rho 是用這個 View 做 Simplex、預測 TARGET 在 Horizon 天後的值時,
    預測與實際的相關係數。抽到重複的組合會重複出現在結果裡。

    embedded 要由 embed 以同一個 target_dimension 展開。
    embed 補過 TARGET 的延遲欄位時,其餘的延遲欄位剛好 target_dimension - 1 欄,
    每個 View 都用上全部。
    """
    rng = np.random.RandomState(RANDOM_SEED)
    others = embedded.columns.drop([TIME, LAGGED_DIRECTION, _TARGET_TODAY]).to_numpy()

    views = []
    for _ in range(trials):
        drawn = others[rng.choice(len(others), target_dimension - 1, replace=False)]
        columns = (_TARGET_TODAY, *(str(c) for c in drawn))
        rho = _simplex_scores(
            embedded, " ".join(columns), _TARGET_TODAY, horizon, embedded=True
        )["rho"]
        views.append(View(float(rho), columns))

    # stable:rho 相同的 View 保留抽到的先後順序,結果才不受排序演算法影響
    ranked = pd.Series([view.rho for view in views]).sort_values(
        ascending=False, kind="stable"
    )
    return tuple(views[i] for i in ranked.index[:top])


def select_model(
    data: pd.DataFrame,
    embedded: pd.DataFrame,
    views: tuple[View, ...],
    horizon: int,
    validation_days: int,
    candidates: Iterable[ModelSettings],
) -> ModelSettings:
    """回傳 candidates 裡驗證區間 log-loss 最小的組合。

    驗證區間是 Library 最後 validation_days 個答案已揭曉的交易日。
    每個組合都以逐日預測的方式預測驗證區間的每一天:以那一天為中心加權,
    只用答案在那一天已揭曉的列 fit,算出 Direction 為 1 的機率。

    - log-loss 相同時取 candidates 裡排在前面的
    - 每一天 fit 出的係數都是 0 的組合不列入,它只會預測加權後的整體比例。這點照 R
    - 每個組合都是這樣時,全部列入

    embedded 要由 embed 從同一個 data 展開。
    """
    x, y = _model_rows(data, embedded, horizon)
    # 最後一列是 Search 起點那一天。包含它在內的最後 horizon 列,答案在那一天都還沒揭曉
    last_revealed = len(embedded) - 1 - horizon
    days = range(last_revealed - validation_days + 1, last_revealed + 1)
    distances = _weighted_distances(embedded, views)

    losses: dict[ModelSettings, float] = {}
    intercept_only: set[ModelSettings] = set()
    for model in candidates:
        probabilities = []
        all_zero = True
        for day in days:
            fitted = _fit_around(x, y, distances[day], day, horizon, model)
            probabilities.append(fitted.predict_proba(x[[day]])[0, 1])
            all_zero = all_zero and not fitted.coef_.any()
        losses[model] = log_loss(
            y[days.start : days.stop], probabilities, labels=[0, 1]
        )
        if all_zero:
            intercept_only.add(model)

    kept = {m: loss for m, loss in losses.items() if m not in intercept_only} or losses
    # dict 保留試的順序,min 在分數相同時回傳最先出現的那一個
    return min(kept, key=kept.__getitem__)


def predict(
    data: pd.DataFrame,
    embedded: pd.DataFrame,
    views: tuple[View, ...],
    model: ModelSettings,
    horizon: int,
) -> int:
    """以最後一列為中心加權 fit logistic 模型,回傳最後一列那一天的 Direction。

    embedded 要由 embed 從同一個 data 展開。
    """
    x, y = _model_rows(data, embedded, horizon)
    today = len(embedded) - 1
    distances = _weighted_distances(embedded, views)[today]
    fitted = _fit_around(x, y, distances, today, horizon, model)
    return int(fitted.predict(x[[today]])[0])


def _simplex_scores(
    data: pd.DataFrame, columns: str, target: str, horizon: int, **settings: object
) -> dict[str, float]:
    """以 Simplex 預測 target 在 Horizon 天後的值,回傳 pyEDM 的 rho、RMSE 與 MAE。

    整段 Library 同時當作找鄰居的範圍與評分的範圍,找鄰居時排除前後 Horizon 天。
    相隔不到 Horizon 天的兩天看的是重疊的未來,不排除的話,
    Simplex 可以靠抄隔壁那一天的答案得到高分。
    """
    # pyEDM 取實際值時看的是整張表,不只 lib 的範圍。
    # 先切掉最後一列(要預測的那一天),評分才只用到 Library
    library = data.iloc[:-1]
    rows = f"1 {len(library)}"
    result = Simplex(
        dataFrame=library,
        columns=columns,
        target=target,
        lib=rows,
        pred=rows,
        Tp=horizon,
        exclusionRadius=horizon,
        showPlot=False,
        **settings,
    )
    return ComputeError(result["Observations"], result["Predictions"])


def _cross_map(
    library: pd.DataFrame,
    feature: str,
    horizon: int,
    dimension: int,
    *,
    time_offset: int,
    library_sizes: list[int],
) -> pd.DataFrame:
    """以 TARGET 的流形 cross-map 到 feature,回傳每個 Library 長度一列的結果。

    結果含 LibSize、rho 與 RMSE。time_offset 就是 pyEDM 的 Tp:
    0 是猜同一天的 feature,-1 是猜前一天的。

    - 每個長度取 library 開頭、延遲湊得齊的那麼多列,當作找鄰居的範圍
    - library 的每一列都拿來預測與評分
    - 找鄰居時排除前後 Horizon 天
    """
    result = CCM(
        dataFrame=library,
        columns=TARGET,
        target=feature,
        E=dimension,
        Tp=time_offset,
        exclusionRadius=horizon,
        # 明列每個長度。只寫三個數時 pyEDM 可能把它讀成「起點 終點 間隔」,那樣不含終點
        libSizes=" ".join(str(size) for size in library_sizes),
        random=False,
        includeData=True,
        showPlot=False,
    )
    # pyEDM 兩個方向都算:PredictStats1 是以 columns 的流形預測 target 的那一個
    return result["PredictStats1"]


def _cross_map_dimension(
    library: pd.DataFrame, feature: str, horizon: int, max_dimension: int
) -> int:
    """回傳 feature 做 CCM 用的嵌入維度。

    每一維都以 TARGET 的流形往回猜 feature 前一天的值,Library 用滿。
    """

    def hindcast_rmse(dimension: int) -> float:
        result = _cross_map(
            library,
            feature,
            horizon,
            dimension,
            time_offset=-1,
            library_sizes=[_full_library(len(library), dimension)],
        )
        return result["RMSE"].iloc[0]

    return _lowest_rmse_dimension(hindcast_rmse, max_dimension)


def _lowest_rmse_dimension(rmse_at: Callable[[int], float], max_dimension: int) -> int:
    """從 2 試到 max_dimension,回傳 RMSE 最小的嵌入維度。

    RMSE 相同時取較小的維度。
    """
    rmse = {e: rmse_at(e) for e in range(2, max_dimension + 1)}
    return min(rmse, key=rmse.get)


def _full_library(rows: int, dimension: int) -> int:
    """嵌入成 dimension 維後,Library 用滿時的長度。

    開頭 dimension - 1 列湊不齊延遲,不能當鄰居。
    pyEDM 在 Tp 為 -1 時收到更長的長度會報錯。
    """
    return rows - (dimension - 1)


def _ccm_library_sizes(rows: int, dimension: int, horizon: int) -> list[int]:
    """CCM 檢定用的 Library 長度,由短到長,最後一點是用滿的長度。

    照 R 每隔 _CCM_LIBRARY_STEP 列取一點。太短的長度不列入:
    Library 裡的每一列排除自己與前後 Horizon 天之後,還要剩 dimension + 1 個鄰居。
    """
    full = _full_library(rows, dimension)
    shortest = dimension + 2 * horizon + 2
    sizes = [*range(_CCM_LIBRARY_STEP, full, _CCM_LIBRARY_STEP), full]
    return [size for size in sizes if size >= shortest]


def _weighted_distances(embedded: pd.DataFrame, views: tuple[View, ...]) -> np.ndarray:
    """回傳列與列之間的距離矩陣:各 View 的歐氏距離,以 rho 占比為權重加總。

    rho 不為正或算不出來的 View 沒有預測能力,權重記為 0。
    沒有任何 View 的 rho 為正時,各 View 等權。
    """
    rho = np.array([view.rho for view in views], dtype=float)
    # NaN 與任何數比較都是 False,所以算不出來的 rho 也記為 0
    skill = np.where(rho > 0, rho, 0.0)
    if skill.sum() > 0:
        weights = skill / skill.sum()
    else:
        weights = np.full(len(views), 1 / len(views))
    distances = np.zeros((len(embedded), len(embedded)))
    for view, weight in zip(views, weights, strict=True):
        distances += squareform(
            pdist(embedded[list(view.columns)].to_numpy(), metric="euclidean") * weight
        )
    return distances


def _model_rows(
    data: pd.DataFrame, embedded: pd.DataFrame, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    """回傳 embedded 每一列的 logistic 輸入與答案。

    輸入是那一列全部特徵的當期值加上 TARGET,不限 CCM 選出的特徵:
    CCM 只決定 View 與距離。第 t 列的答案是第 t + horizon 列的 LAGGED_DIRECTION,
    也就是第 t 天的 Direction。最後 horizon 列的答案還沒揭曉,記為缺值。
    """
    # embed 丟掉的是開頭延遲湊不齊的列,所以以時間欄對齊
    rows = data[data[TIME].isin(embedded[TIME])]
    x = rows.drop(columns=[TIME, LAGGED_DIRECTION]).to_numpy()
    y = rows[LAGGED_DIRECTION].shift(-horizon).to_numpy()
    return x, y


def _fit_around(
    x: np.ndarray,
    y: np.ndarray,
    distances: np.ndarray,
    center: int,
    horizon: int,
    model: ModelSettings,
) -> LogisticRegression:
    """以第 center 列為中心加權,fit 彈性網路 logistic。

    只用答案在第 center 列那一天已揭曉的列,也就是第 0 到第 center - horizon 列。
    distances 是每一列到中心的多視角距離。各列的權重是 exp(-theta · d / d̄),
    d̄ 是進 fit 那些列的距離平均。權重正規化成平均為 1,經由樣本權重進入
    加權對數概似;輸入與答案都不縮放。
    """
    revealed = slice(0, center - horizon + 1)
    d = distances[revealed]
    weights = np.exp(-model.theta * d / d.mean())
    logistic = LogisticRegression(
        # 權重平均為 1 時,sklearn 的目標函數除以 C 與列數的乘積,
        # 就是 glmnet 以 lambda 表示罰則的那一個
        C=1 / (len(d) * model.penalty),
        l1_ratio=model.l1_ratio,
        solver="saga",
        max_iter=_MAX_ITER,
        random_state=RANDOM_SEED,
    )
    return logistic.fit(
        x[revealed], y[revealed], sample_weight=weights / weights.mean()
    )
