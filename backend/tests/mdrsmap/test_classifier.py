"""search 與 forecast 的對外行為。

回歸測試以論文的 2330 資料與預設設定執行,驗證重構沒有改變演算法算出的結果。
標準答案 data/2330_directions.csv 在鎖定的環境(backend 的 dev stage 容器)下
以這個套件產生,只有刻意改變演算法時才重新產生它。
"""

import multiprocessing
import warnings
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from mdrsmap import Config, Params, forecast, search
from mdrsmap.edm import TARGET, ModelSettings, View

PAPER_HORIZON = 10
PAPER_START = date(2023, 7, 1)
GOLDEN = Path(__file__).parent / "data" / "2330_directions.csv"

# 調小到 Search 幾秒內跑完。結果不對應論文,只用來驗證操作之間的一致性
FAST = Config(
    top_views=5,
    max_embedding_dimension=3,
    max_lag=3,
    thetas=(0, 2),
    penalties=(0.01, 0.1),
    l1_ratios=(0.9, 0.1),
    validation_days=20,
    random_search_trials=20,
)


@pytest.fixture(scope="module")
def paper_search(paper_features):
    return search(paper_features, PAPER_HORIZON, PAPER_START)


@pytest.fixture(scope="module")
def fast_features(paper_features):
    return paper_features.loc[
        "2022-07-01":"2023-07-31", ["close", "volume", "MACD", "RSI14"]
    ]


@pytest.fixture(scope="module")
def fast_search(fast_features):
    return search(fast_features, PAPER_HORIZON, PAPER_START, FAST)


@pytest.fixture(scope="module")
def ccm_params(fast_features):
    """在 fast_features 加上幾個合成特徵後做 Search,回傳找到的 Params。

    momentum 是過去 Horizon 天的報酬,與當天揭曉的 Forward Return 高度相關。
    其餘各欄怎麼來、為什麼不該入選,寫在用到它的測試裡。
    """
    momentum = fast_features["close"].pct_change(PAPER_HORIZON).bfill()
    rows = len(fast_features)
    features = fast_features.assign(
        momentum=momentum,
        drift=np.random.default_rng(3).normal(size=rows).cumsum(),
        fading=momentum.where(
            np.arange(rows) < rows // 2,
            np.random.default_rng(1).normal(0, momentum.std(), rows),
        ),
        faint=momentum + np.random.default_rng(2).normal(0, 6 * momentum.std(), rows),
    )
    params, _ = search(features, PAPER_HORIZON, PAPER_START, FAST)
    return params


def _horizon_one_rule(rule):
    """造一份 Horizon 為 1、Direction 依 rule 由 x 決定的資料。

    回傳特徵表、以前一天的 x 當 View 的 Params,與每一天的 Direction。
    x 每天隨機取 -1 或 1。模型的輸入只有當天的值,前一天的 x 只經由 View
    決定哪些列與預測日相似。
    """
    days = pd.bdate_range("2022-01-03", periods=240)
    x = pd.Series(np.random.default_rng(0).choice([-1.0, 1.0], size=len(days)), days)
    direction = rule(x).astype(int)
    # Horizon 為 1 時,Direction 是隔天的收盤價是否不低於當天
    close = 1000 + (2 * direction - 1).cumsum().shift(1, fill_value=0)
    params = Params(
        horizon=1,
        start=days[200].date(),
        library_length=199,
        max_lag=2,
        features=("x",),
        views=(View(rho=1.0, columns=("x(t-1)",)),),
        model=ModelSettings(theta=8.0, penalty=0.01, l1_ratio=0.5),
    )
    return pd.DataFrame({"close": close, "x": x}), params, direction


@pytest.fixture
def previous_day_rule():
    """Direction 是 x 當天與前一天是否同號。

    theta 夠大時,模型幾乎只看前一天的 x 與預測日相同的那些列,
    在那些列裡 Direction 完全由當天的 x 決定。
    所以延遲欄位取自真正的前一天時,每一天的預測都等於它的 Direction。
    """
    return _horizon_one_rule(lambda x: x == x.shift(1))


@pytest.fixture
def previous_day_state():
    """Direction 只看前一天的 x 是否為 1,當天的輸入裡沒有它的資訊。

    與預測日相似的列,也就是前一天的 x 與預測日相同的列,Direction 全部相同。
    """
    return _horizon_one_rule(lambda x: x.shift(1) == 1)


@pytest.mark.slow
def test_search_directions_match_golden(paper_search):
    _, directions = paper_search
    golden = pd.read_csv(GOLDEN, dtype={"date": str})
    assert dict(
        zip(directions.index.strftime("%Y-%m-%d"), directions, strict=True)
    ) == dict(zip(golden["date"], golden["direction"], strict=True))


@pytest.mark.slow
def test_daily_fits_converge_on_paper_data(paper_features, paper_search):
    # Search 挑參數時,少數候選組合的 fit 可能不收斂,它們的警告照常顯示。
    # Forecast 與 Backtest 用的是選出的那一組,它每一天的 fit 都要收斂
    params, _ = paper_search
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        forecast(paper_features, params, since=params.start)


def test_forecast_with_saved_params_matches_one_search_run(fast_features, fast_search):
    params, searched = search(
        fast_features.loc[:"2023-07-14"], PAPER_HORIZON, PAPER_START, FAST
    )
    continued = forecast(
        fast_features, params, since=searched.index[-1] + pd.Timedelta(days=1)
    )
    pd.testing.assert_series_equal(pd.concat([searched, continued]), fast_search[1])


def test_forecast_rejects_days_inside_library(fast_features, fast_search):
    params, _ = fast_search
    with pytest.raises(ValueError, match="Library"):
        forecast(fast_features, params, since=date(2023, 6, 30))


def test_forecast_rejects_since_without_full_library_before_it(
    fast_features, fast_search
):
    params, _ = fast_search
    with pytest.raises(ValueError, match="湊不滿"):
        forecast(fast_features.iloc[1:], params, since=params.start)


def test_prediction_ignores_rows_after_its_day(fast_features, fast_search):
    params, searched = fast_search
    day = searched.index[10]
    changed = fast_features.copy()
    changed.loc[changed.index > day] *= 3

    predicted = forecast(changed, params, since=params.start)

    pd.testing.assert_series_equal(predicted[:day], searched[:day])


@pytest.mark.parametrize(
    "older_rows",
    [lambda table: table.iloc[:10] * 3, lambda table: table.iloc[:0]],
    ids=["changed", "removed"],
)
def test_prediction_ignores_rows_older_than_its_library(
    fast_features, fast_search, older_rows
):
    params, searched = fast_search
    # since 是起點之後第 10 個交易日,特徵表最舊的 10 列在它用到的範圍之外
    since = searched.index[10]
    features = pd.concat([older_rows(fast_features), fast_features.iloc[10:]])

    predicted = forecast(features, params, since.date())

    pd.testing.assert_series_equal(predicted, searched[since:])


def test_every_searched_view_includes_the_forward_return_revealed_that_day(
    fast_search,
):
    params, _ = fast_search
    assert all(f"{TARGET}(t-0)" in view.columns for view in params.views)


def test_target_embedding_dimension_stays_between_two_and_configured_maximum(
    fast_search,
):
    # 每個 View 的欄位數就是目標的嵌入維度。不設上限時,這份資料會選到超過 3 的維度
    params, _ = fast_search
    assert {len(view.columns) for view in params.views} <= set(
        range(2, FAST.max_embedding_dimension + 1)
    )


def test_search_picks_model_settings_among_the_configured_candidates(fast_search):
    params, _ = fast_search
    assert params.model.theta in FAST.thetas
    assert params.model.penalty in FAST.penalties
    assert params.model.l1_ratio in FAST.l1_ratios


def test_directions_do_not_depend_on_the_views_when_theta_is_zero(fast_features):
    # theta 為 0 時所有列等權,View 算出的距離不起作用。
    # 保留的 View 個數不同,距離就不同
    plain = replace(FAST, thetas=(0,))
    _, many = search(
        fast_features, PAPER_HORIZON, PAPER_START, replace(plain, top_views=5)
    )
    _, one = search(
        fast_features, PAPER_HORIZON, PAPER_START, replace(plain, top_views=1)
    )
    pd.testing.assert_series_equal(one, many)


def test_search_predicts_when_views_need_more_columns_than_the_lags_offer():
    # 收盤價是隨機漫步,在這組設定下 CCM 不會選進任何特徵。
    # max_lag 為 1 時,除了目標當天那一欄沒有其餘的延遲欄位,而 View 至少要 2 欄
    days = pd.bdate_range("2022-01-03", periods=300)
    steps = np.random.default_rng(1).normal(0, 0.01, len(days))
    features = pd.DataFrame({"close": 1000 * np.exp(np.cumsum(steps))}, days)
    config = replace(FAST, max_lag=1, max_embedding_dimension=4)

    params, directions = search(features, PAPER_HORIZON, days[250].date(), config)

    assert params.features == ()
    assert directions.index.equals(days[250:])


def test_search_selects_a_feature_that_tracks_the_forward_return(ccm_params):
    assert "momentum" in ccm_params.features


def test_search_leaves_out_drifting_noise_unrelated_to_close(ccm_params):
    # drift 是隨機漫步:與收盤價無關,但像價格一樣一天只變一點。
    # 只看前後幾天就猜得準它的值,這不是它影響目標的證據
    assert "drift" not in ccm_params.features


def test_search_leaves_out_a_feature_whose_rho_falls_as_the_library_grows(
    ccm_params,
):
    # fading 在特徵表的前半段就是 momentum,後半段換成同樣尺度的雜訊。
    # Library 短的時候鄰居都在前半段,猜得準;Library 越長,鄰居混進越多後半段的列,
    # 猜得越不準
    assert "fading" not in ccm_params.features


def test_search_leaves_out_a_feature_whose_final_rho_is_below_the_critical_value(
    ccm_params,
):
    # faint 是 momentum 加上六倍標準差的雜訊,跟著目標但跟得很弱。
    # 在這個種子下,它的 rho 隨 Library 長度顯著上升,用滿時卻低於臨界值。
    # 終點低於臨界值的特徵,上升多半是碰巧,所以這裡只能用固定種子的實例
    assert "faint" not in ccm_params.features


def test_search_in_spawned_process_matches_in_process(fast_features, fast_search):
    # spawn 在新的直譯器裡重新 import 套件,輸入與結果都要經過 pickle
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        _, directions = pool.apply(
            search, (fast_features, PAPER_HORIZON, PAPER_START, FAST)
        )
    pd.testing.assert_series_equal(directions, fast_search[1])


def test_search_writes_nothing_to_stdout(fast_features, capfd):
    search(fast_features.loc[:"2023-07-07"], PAPER_HORIZON, PAPER_START, FAST)
    assert capfd.readouterr().out == ""


def test_forecast_takes_lags_from_the_days_right_before_each_day(previous_day_rule):
    features, params, direction = previous_day_rule
    directions = forecast(features, params, since=params.start)
    assert directions.tolist() == direction[directions.index].tolist()


def test_forecast_follows_the_direction_of_days_in_a_similar_state(
    previous_day_state,
):
    # 輸入讀不出 Direction,只有權重分得出哪些列與預測日相似。
    # 權重真的進入 logistic 時,模型學到的是相似那些列的 Direction 比例;
    # 只把遠處列的輸入縮小的話,模型仍以整體的 Direction 比例為準
    features, params, direction = previous_day_state

    directions = forecast(features, params, since=params.start)

    assert directions.tolist() == direction[directions.index].tolist()


@pytest.mark.parametrize("rho", [-0.5, float("nan")])
def test_views_without_positive_rho_do_not_affect_forecast(previous_day_rule, rho):
    features, params, _ = previous_day_rule
    # 排除前後 Horizon 天之後,rho 偏低是常態。rho 總和為負時,
    # 以 rho 占比當權重會讓權重反號,前一天的 x 與預測日不同的列反而變近
    params = replace(params, views=(View(rho=0.2, columns=("x(t-1)",)),))
    baseline = forecast(features, params, since=params.start)
    unskilled = View(rho=rho, columns=("x(t-0)",))

    directions = forecast(
        features,
        replace(params, views=(*params.views, unskilled)),
        since=params.start,
    )

    pd.testing.assert_series_equal(directions, baseline)


def test_views_still_set_the_distance_when_none_has_positive_rho(previous_day_rule):
    features, params, _ = previous_day_rule
    baseline = forecast(features, params, since=params.start)
    # 兩個 View 與 params 唯一的 View 看同一欄,任何非負且總和為 1 的權重,距離都相同
    views = (
        View(rho=-0.3, columns=("x(t-1)",)),
        View(rho=float("nan"), columns=("x(t-1)",)),
    )

    directions = forecast(features, replace(params, views=views), since=params.start)

    pd.testing.assert_series_equal(directions, baseline)


def test_forecast_still_predicts_when_a_feature_never_varied_in_library(
    previous_day_rule,
):
    features, params, direction = previous_day_rule
    # 例如長期沒有法人交易的股票:買賣超連續幾百天都是 0,到預測日才有值
    last = features.index[-1]
    features = features.assign(flat=0.0)
    features.loc[last, "flat"] = 5.0
    params = replace(params, features=("x", "flat"))

    directions = forecast(features, params, since=last.date())

    assert directions.tolist() == [direction[last]]
