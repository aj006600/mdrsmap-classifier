"""MDR S-map 分類器的兩個對外操作:做 Search 並逐日預測,以及沿用已存的參數逐日預測。

兩個操作都以同一個方式預測每一天:取那一天之前固定數量的連續交易日當 Library,
接上那一天的資料,正規化後依參數重新建模。
所以同一天的 Direction 不論是 Search 當下算的、還是之後沿用參數補算的,結果都相同。
"""

from dataclasses import dataclass
from datetime import date

import pandas as pd

from mdrsmap import edm
from mdrsmap.config import Config


@dataclass(frozen=True)
class Params:
    """Search 找到的參數,之後的交易日沿用它預測 Direction。"""

    horizon: int
    start: date
    """Search 時第一個預測的交易日。Search 只用特徵表裡這一天(含)以前的列。"""
    library_length: int
    """Search 時特徵表裡 start 之前的列數。之後每一天都以它之前這麼多列當 Library。"""
    max_lag: int
    features: tuple[str, ...]
    """CCM 選出的特徵,順序就是模型輸入欄位的順序。"""
    views: tuple[edm.View, ...]
    model: edm.ModelSettings


def search(
    features: pd.DataFrame,
    horizon: int,
    start: date,
    config: Config = Config(),
) -> tuple[Params, pd.Series]:
    """以 start 當天與之前的資料做 Search,再從 start 逐日預測到特徵表的最後一天。

    features 的格式:

    - index 是交易日(DatetimeIndex),由舊到新排列
    - 每一欄是一個數值特徵,不能有缺值
    - 每一列只能含當天收盤後已知的值,因為 Search 也會用到 start 當天那一列
    - 必須有收盤價 `close` 欄
    - 欄名不能含空白
    - 欄位的順序會影響 Search 的結果

    start 不是交易日時,從它之後的第一個交易日開始。

    回傳找到的參數,以及從 start 起每個交易日的 Direction(0 或 1,以交易日為 index)。
    最後 Horizon 個交易日的實際 Direction 還沒揭曉,它們的預測就是 Forecast。
    """
    table = _modeling_table(features, horizon)
    first = int(table.index.searchsorted(pd.Timestamp(start)))
    data = _library_with(table, first, first)

    target_dimension = edm.target_embedding_dimension(data, config.validation_days)
    selected = tuple(
        edm.select_features(data, target_dimension, config.max_embedding_dimension)
    )
    embedded = edm.embed(data, selected, config.max_lag)
    views = edm.random_views(
        embedded,
        target_dimension,
        config.validation_days,
        config.random_search_trials,
        config.top_views,
    )
    params = Params(
        horizon=horizon,
        start=table.index[first].date(),
        library_length=first + horizon,
        max_lag=config.max_lag,
        features=selected,
        views=views,
        model=edm.select_model(
            embedded, views, config.thetas, horizon, config.validation_days
        ),
    )
    return params, _directions(table, params, first)


def forecast(features: pd.DataFrame, params: Params, since: date) -> pd.Series:
    """沿用 Search 找到的參數,從 since 逐日預測到特徵表的最後一天。

    features 的格式同 search。每一天的 Library 是 features 裡它之前的
    params.library_length 列,所以 since 之前至少要有這麼多列。
    這些列要與 Search 時的特徵表相同,結果才會與 Search 當下一次跑完的相同。
    since 不能早於 params.start:更早的日子屬於 Search 用過的 Library。

    回傳從 since 起每個交易日的 Direction(0 或 1,以交易日為 index)。
    """
    if pd.Timestamp(since) < pd.Timestamp(params.start):
        raise ValueError(
            f"since ({since}) 早於 Search 的起點 ({params.start}),那些日子屬於 Library"
        )
    available = int(features.index.searchsorted(pd.Timestamp(since)))
    if available < params.library_length:
        raise ValueError(
            f"since ({since}) 之前只有 {available} 個交易日,"
            f"不足 Library 的 {params.library_length} 個"
        )
    table = _modeling_table(features, params.horizon)
    return _directions(table, params, available - params.horizon)


def _modeling_table(features: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """在特徵表最後加上 Horizon 天前的 Direction,並丟掉算不出它的開頭幾列。"""
    close = features["close"]
    lagged = (close.rolling(horizon).mean() - close.shift(horizon) >= 0).astype(float)
    return features.assign(**{edm.TARGET: lagged}).iloc[horizon:]


def _directions(table: pd.DataFrame, params: Params, first: int) -> pd.Series:
    days = range(first, len(table))
    return pd.Series(
        [_predict_day(table, day, params) for day in days],
        index=table.index[first:],
        name="direction",
        dtype=int,
    )


def _predict_day(table: pd.DataFrame, day: int, params: Params) -> int:
    # 建模表比特徵表少了開頭算不出 TARGET 的 Horizon 列
    data = _library_with(table, day, params.library_length - params.horizon)
    embedded = edm.embed(data, params.features, params.max_lag)
    return edm.predict(embedded, params.views, params.model, params.horizon)


def _library_with(table: pd.DataFrame, day: int, length: int) -> pd.DataFrame:
    """Library(第 day 列之前的 length 列)接上第 day 列,正規化成 edm 各步驟吃的格式。

    每一欄以 Library 的平均與標準差做 z-score,第 day 列套用同一組平均與標準差。
    這樣第 day 列出現極端值時,Library 各列正規化後的值不會跟著改變。
    Library 裡每一列都相同的欄位沒有標準差可以除,整欄連同第 day 列都記為 0。
    """
    rows = table.iloc[day - length : day + 1].reset_index(drop=True)
    library = rows.iloc[:-1]
    constant = library.min() == library.max()
    data = (rows - library.mean()) / library.std().mask(constant, 1.0)
    data.loc[:, constant] = 0.0
    data.insert(0, edm.TIME, range(1, len(data) + 1))
    return data
