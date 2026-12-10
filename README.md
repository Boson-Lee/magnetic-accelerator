# V 形永久磁鐵軌道中的磁輪動力學：磁位能與摩擦耗散的競爭

*Dynamics of a Magnetic Wheel on a V-Shaped Permanent-Magnet Track: Competition between Magnetic Potential Energy and Frictional Dissipation.*

本 repo 收錄大學部專題研究「磁力加速器」的分析程式、圖表原始數據與完整書面報告。磁輪（兩個軸向磁化的環形磁鐵套在輪軸兩端）在 V 形排列的方形磁鐵軌道旁由靜止釋放，受磁斥力加速；本專題改變軌道夾角、磁鐵數量、磁鐵間距與軌道寬度，量測磁輪的終點速度，並以磁偶極模型定量解釋。

- 完整報告：[磁力加速器_書面報告.pdf](磁力加速器_書面報告.pdf)（Markdown 原始檔：[磁力加速器_書面報告.md](磁力加速器_書面報告.md)）

## 主要結果

- 以名目剩磁 1.2 T 計算磁偶極位能，只擬合一個等效滾動摩擦係數（μ<sub>r</sub> = 0.014），模型在樣本內解釋約四分之三的數據變異（R² = 0.77），並穩健重現夾角、間距、寬度與放終點四條曲線的趨勢。
- 留一組交叉驗證中，間距與寬度兩組的樣本外預測誤差遠低於以組平均值預測。
- 摩擦使速度隨間距下降得比無摩擦模型快，並可能使磁鐵數量存在最佳值；但數據略偏好比名目值稍強的磁力（最佳磁力縮放係數 k ≈ 1.18，範圍約 0.98 至 1.37，不排除名目值），磁力、磁輪位置與摩擦互相補償，這部分仍屬待檢驗的假說（報告 5.2 節、圖6）。

## 程式結構

| 檔案 | 內容 |
|---|---|
| `模擬程式/data.py` | 由原始圖表讀回的實驗數據（每個條件一筆） |
| `模擬程式/model.py` | 多點磁偶極三維模型：幾何換算 `layout()`、光電閘位置 `gate_x()`、磁位能 `potential()`、運動方程積分 `simulate()` |
| `模擬程式/theory.py` | 連續磁偶極線近似（一維數值積分） |
| `模擬程式/run_all.py` | 主模型擬合、基準配置模擬、圖表原始數據與參數掃描 |
| `模擬程式/review_checks.py` | 模型比較與敏感度分析（報告表4、表5） |
| `模擬程式/robustness.py` | 磁力與摩擦的退化輪廓、留一組交叉驗證、基準點與幾何敏感度（報告圖6、4.6 節；圖檔為 `fig7_磁力與摩擦退化`） |
| `模擬程式/release_check.py` | 能量起點（位能最高點或釋放點）對擬合結果的影響（報告 2.3、4.5 節） |
| `模擬程式/figures.py` | 繪製報告圖1 至圖7，並執行面板對齊檢查 |
| `模擬程式/audit_panel_alignment.py` | 第三方面板對齊檢查工具（Apache 2.0，見下方授權） |
| `模擬程式/export_word.ps1` | 以 md-to-word 與 Word 把報告 Markdown 匯出為 .docx 與 PDF（Windows） |

輸出寫入 `圖表/`：圖檔（PNG、PDF）、`source_data/` 中每張圖的原始數據，以及 `模擬結果.json`、`審稿補充分析.json`、`穩健性分析.json`。

## 重現

需要 Python 3.10 以上。

```bash
pip install -r requirements.txt
cd 模擬程式
python run_all.py        # 主模型擬合與圖表原始數據（約數分鐘）
python review_checks.py  # 模型比較與敏感度分析
python robustness.py     # 退化輪廓與交叉驗證
python release_check.py  # 能量起點的檢驗（只印出結果）
python figures.py        # 繪圖
```

若取得新的量測，修改 `data.py` 後依序重跑即可更新全部結果；若量得實際剩磁、磁輪位置或滾動摩擦係數，修改 `model.py` 中 `Params` 的對應欄位。

## 數據說明與限制

- 實驗數據由本組先前報告的圖表讀回（讀值誤差約 ±0.3 cm/s），每個條件只有一筆量測，量測的隨機誤差未知。
- 軌道磁鐵的磁化方向、剩磁、磁輪到軌道中線的距離與磁輪質量均為推定值，對結論的影響見報告表5。

## 授權

程式碼以 MIT License 釋出（見 [LICENSE](LICENSE)）。`模擬程式/audit_panel_alignment.py` 取自 [Yuan1z0825/nature-skills](https://github.com/Yuan1z0825/nature-skills)，依 Apache License 2.0 使用（見 [third_party/LICENSE-APACHE-2.0-nature-skills](third_party/LICENSE-APACHE-2.0-nature-skills)）。
