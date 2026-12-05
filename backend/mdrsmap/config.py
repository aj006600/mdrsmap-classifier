"""演算法的設定值,集中在一處。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """演算法的設定值。

    theta 與罰則的候選值取自 R 示範程式的範圍,其餘的預設值是論文的值。
    調小這些值可以讓 Search 快很多。
    """

    top_views: int = 100
    """多視角隨機搜尋後,保留幾個 rho 最高的 View 來算加權距離。"""

    max_embedding_dimension: int = 10
    """目標與 CCM 特徵選擇的每個特徵,最多試到幾維的嵌入。

    兩者都從 2 維起試,所以這個值至少要是 2。
    """

    max_lag: int = 10
    """每個特徵展開成幾個延遲欄位,包含當天。"""

    thetas: tuple[float, ...] = (0, 0.1, 0.5, 1, 2, 4, 8)
    """S-map 權重的 theta 候選值。theta 為 0 時所有列等權,就是一般的 logistic。"""

    penalties: tuple[float, ...] = (10**-3, 10**-2.25, 10**-1.5, 10**-0.75, 10**0)
    """彈性網路罰則強度的候選值,以 glmnet 的 lambda 表示。"""

    l1_ratios: tuple[float, ...] = (0.9, 0.7, 0.5, 0.3, 0.1)
    """彈性網路的罰則裡 L1 所占比例的候選值。"""

    validation_days: int = 60
    """Library 最後幾個答案已揭曉的交易日當作驗證區間,用來挑 theta 與罰則。

    每個候選組合在驗證區間的每一天各 fit 一次,挑參數的時間與它成正比。
    """

    random_search_trials: int = 10_000
    """多視角隨機搜尋總共抽幾次 View。

    這一步與挑 theta 和罰則是 Search 最花時間的兩步。
    """
