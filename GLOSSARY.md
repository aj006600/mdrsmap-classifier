# MDR S-map Classifier

用 MDR S-map 預測台股個股未來幾個交易日的漲跌方向。這份詞彙表定義專案裡的用詞,文件、API 與介面都用這裡的名字。

## Language

**Direction**:
未來 Horizon 個交易日的平均收盤價是否不低於今天的收盤價。是記為 1,否記為 0。
_Avoid_: 漲跌、label、`y_10` 這類欄位名

**Horizon**:
Direction 往未來看的交易日數。
_Avoid_: tp、TP、預測期

**Forward Return**:
未來 Horizon 個交易日的平均收盤價相對當天收盤價的變動比例。Direction 就是它是否不低於 0。
_Avoid_: 報酬率、return

**Forecast**:
對實際結果還沒揭曉的交易日算出的 Direction。最近 Horizon 個交易日的實際結果都還沒揭曉,所以每一天各有一筆 Forecast。
_Avoid_: realtime、single_pred、即時預測

**Backtest**:
對過去一段期間逐日做 Forecast,再和實際的 Direction 比對算出準確率。
_Avoid_: backtrade

**Search**:
為一支股票與一個 Horizon 找出建模參數的步驟,只用起點之前的資料,找到的參數在之後的交易日沿用。
_Avoid_: first_pred、訓練、調參

**Library**:
預測某一天時用來建模的歷史資料列,沿用 EDM 領域的原名。它是那一天之前固定數量的連續交易日,長度取自 Search 當時的 Library。Library 是滑動視窗:預測下一個交易日時,整個視窗往後移一天。
_Avoid_: 訓練集

**View**:
用來比較兩個交易日的狀態有多相似的一組延遲欄位。每個 View 都含當天收盤後剛揭曉的 Forward Return(Horizon 個交易日前那一天的),其餘欄位隨機抽出。Search 依每個 View 預測那一天 Forward Return 的能力排名,留下最好的幾個;兩天之間的距離由這幾個 View 各自算出的距離加權而成。
_Avoid_: 視角組合
