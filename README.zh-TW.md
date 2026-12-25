# 因果分解分析（Causal decomposition analysis）

本倉庫是下列論文的程式：

> Yang, A. C., Peng, C.-K. & Huang, N. E. Causal decomposition in the mutual causation system. *Nature Communications* **9**, 3378 (2018). https://www.nature.com/articles/s41467-018-05845-7

**2.0 版可以在 MATLAB 和 Python 使用，兩邊算出相同的數字。** Python 套件算出的本質模態函數（IMF）與 MATLAB 逐位元相同；由 IMF 再算出的量（相位同調、因果矩陣）差異在 1e-13 以內。兩邊各有一個指令，可以在你自己的電腦上檢查這件事。

English: [README.md](README.md)

## 2.0 版新增了什麼

- **Python 套件**（`python/`，匯入名稱 `causaldecomp`）：函式名稱、引數順序與輸出都和 MATLAB 工具箱相同，另附可選用的 GPU 版本。
- **MATLAB 工具箱已解壓縮**放在 `matlab/`，可直接使用。1.0 版的檔案逐位元未變。
- **純 MATLAB 的篩分程式**（`cd_emd.m`）。1.0 版需要編譯檔，而編譯檔只有 Windows 和 64 位元 Linux 的版本。純 MATLAB 版的輸出與編譯檔完全相同，所以沒有編譯檔的平台也能執行。
- **兩種語言共用一份標準。** MATLAB 的 `cd_verify` 和 Python 的 `python -m causaldecomp --verify` 都拿同一份參考檔來比對，這份檔案是 MATLAB 用已發表的程式算出來的。
- **兩邊都有的小工具：** 解讀因果矩陣、套用論文的雜訊水準準則、執行論文的三個掠食者－獵物範例。

2.0 版改變的是程式的包裝與檢查方式，沒有改變計算內容：`causal_decomposition` 的結果與 1.0 版相同。

## MATLAB

```matlab
run('<倉庫路徑>/matlab/cd_setup.m')      % 每次開啟 MATLAB 執行一次；cd_setup('save') 可永久保存路徑

load ecosystem_data
causal_matrix = causal_decomposition(DIDI, PARA, 0.35, 1000)
cd_direction(causal_matrix)              % 同一個矩陣，加上每個 IMF 的判讀

cd_run_examples                          % 論文的三個範例
cd_verify('quick')                       % 檢查本機安裝（cd_verify 為完整檢查）
```

`causal_matrix` 每一列是一對 IMF，共四欄：序列 1 對序列 2 的相對因果強度、序列 2 對序列 1 的相對因果強度、序列 1 對序列 2 的絕對因果強度、序列 2 對序列 1 的絕對因果強度。方法說明與教學請見手冊（PDF）。

**需求。** 核心函式使用 `hilbert`（Signal Processing Toolbox），雜訊水準檢定使用 `corr`（Statistics and Machine Learning Toolbox）。沒有安裝這些工具箱時，`cd_setup` 會從 `matlab_fallback/` 加入替代函式；已安裝的工具箱一律優先。請用 `cd_setup` 設定路徑，不要把整個倉庫連同子資料夾一起加入路徑。新增的 `cd_*` 函式需要 R2015a 以上。本倉庫的內容都在 R2026a 上執行過。

**沒有編譯檔的平台**（macOS、MATLAB Online）。`cd_setup` 發現缺少 `eemd/emd.<mexext>` 時會改用 `cd_emd`，速度約為編譯檔的十分之一到四十分之一：Didinium 範例約 20 秒，600 點的一對序列約 1 分鐘。在這類平台上請先執行 `cd_verify('quick')`。如果你的平台有編譯檔但無法載入，可用 `cd_setup('plain')` 改用純 MATLAB 版。

## Python

```
pip install ./python            # 在下載的倉庫中執行；需要 Python 3.9 以上、NumPy、SciPy、Numba
python -m causaldecomp --verify --quick
```

```python
import causaldecomp as cd

d  = cd.load_ecosystem_data()                       # ecosystem_data.mat 的變數
cm = cd.causal_decomposition(d['DIDI'], d['PARA'], 0.35, 1000)
for row in cd.direction(cm):
    print(row['imf'], row['rel12'], row['direction'])
```

命令列：

```
python -m causaldecomp data.csv                      兩欄：序列 1、序列 2
python -m causaldecomp data.csv --rnoise 0.35 --ne 1000 --plot fig.png --json out.json
python -m causaldecomp data.mat --vars DIDI PARA     .mat 檔中的變數
python -m causaldecomp data.csv --select             先套用論文的雜訊水準準則
```

第一次呼叫時 Numba 會編譯篩分程式（幾秒鐘，之後有快取）。沒有 Numba 也能執行，但慢約 50 倍。畫圖才需要 Matplotlib。

**GPU（選用）。** `causaldecomp.gpu` 在 NVIDIA GPU 上計算集成，結果與 CPU 版逐位元相同。需要驅動程式與 NVRTC（`pip install nvidia-cuda-nvrtc-cu12`、CUDA 或 PyTorch 皆可），不需要 CUDA toolkit。以 `python -m causaldecomp.gpu --verify` 檢查。

## 兩種語言的對照

| | MATLAB | Python（`import causaldecomp as cd`） |
|---|---|---|
| 範例資料 | `load ecosystem_data` | `d = cd.load_ecosystem_data()` |
| 因果矩陣 | `causal_decomposition(s1, s2, 0.35, 1000)` | `cd.causal_decomposition(s1, s2, 0.35, 1000)` |
| 判讀矩陣 | `cd_direction(cm)` | `cd.direction(cm)` |
| 集成 EMD（每列一個模態） | `eemd(y, 0.35, 1000, 0)` | `cd.eemd(y, 0.35, 1000)` |
| 不加雜訊的 EMD | `eemd(y, 0, 1, 0)` | `cd.eemd(y, 0, 1)` |
| 各雜訊水準的可分離性 | `[r, sep] = check_separability(s1, s2)` | `r, sep = cd.check_separability(s1, s2)` |
| 各雜訊水準的非正交洩漏 | `[r, leak] = check_ortho(s1, s2)` | `r, leak = cd.check_ortho(s1, s2)` |
| 單一序列的可分離性 | `check_IMF_separability(s, r, ne)` | `cd.check_IMF_separability(s, r, ne)` |
| 雜訊水準準則 | `cd_choose_noise_level(s1, s2)` | `cd.choose_noise_level(s1, s2)` |
| 成對 IMF 圖 | `plot_pairedimfs(t, s1, s2, 0.35, 1000, [])` | `cd.plotting.plot_pairedimfs(t, s1, s2, 0.35, 1000)` |
| 檢查安裝 | `cd_verify` | `python -m causaldecomp --verify` |
| 論文範例 | `cd_run_examples` | `python python/examples/run_examples.py` |

引數順序依照論文：**序列 1 在前**；第一欄的相對強度大於 0.5，讀作「在該時間尺度上序列 1 驅動序列 2」。生態範例中掠食者是序列 1。

在 MATLAB 中也可以直接呼叫 Python 套件：`cd_python('causal_decomposition', s1, s2, 0.35, 1000)`。

## 兩邊有多接近

| 階段 | MATLAB 與 Python | 檢查方式 |
|---|---|---|
| `eemd.m` 加入的雜訊（`randn('seed',1)`） | 完全相同 | MATLAB 寫出的 1,000 萬個亂數 |
| 每一個 EMD 模態 | 完全相同 | 17 條測試序列、40 對新的隨機序列 |
| 每一個集成模態（任何雜訊水準與集成數） | 完全相同 | 同上 |
| 正規化變異數 | 完全相同 | 8 對 |
| 相位同調、因果矩陣 | 1e-13 以內（通常 1e-15） | 8 對、論文的 3 個範例、40 對隨機序列 |
| 可分離性與洩漏曲線 | 約 1e-16 | 論文的 3 個範例 |
| 每個 IMF 的判讀（1→2、2→1、無） | 60/60；隨機序列 243/243 | |

IMF 之後最末幾位數不同，是因為 NumPy 的 FFT 與 C 數學函式庫取代了 MATLAB 使用的 FFTW 與自家函式庫。

**實際執行過的環境。** 64 位元 Windows 上的 MATLAB R2026a：`cd_verify` 以編譯版和純 MATLAB 版篩分程式都回報「與參考檔逐位元相同」；`cd_emd` 與編譯版在 4,117 次比對中全部相同。同一台電腦上的 Python 3.12（NumPy 2.4、SciPy 1.18、Numba 0.65）：完整驗證與所有測試通過（CPU 與 GPU）。Linux（glibc 2.43）上的 Python 3.14（未安裝 Numba）：雜訊在 400,000 次抽樣中全部與 MATLAB 相同，快速驗證回報模態完全相同。macOS 與其他 MATLAB 版本沒有測試過，請在該環境執行驗證；如果模態只在捨入誤差內相符，請看 `help cd_verify`。完整紀錄見 [VERIFICATION.md](VERIFICATION.md)。

## 關於原始程式值得知道的事

以下是 1.0 版本身的性質，2.0 版照原樣重現，沒有更動。

- **每次呼叫都加入同一組雜訊。** `eemd.m` 每次被呼叫都重設亂數種子，所以序列 1、序列 2 以及每一次重新分解（長度相同時）加入的是同一組雜訊，結果可以完全重複。在 Python 中，`causal_decomposition(..., noise_source=cd.independent_noise(seed))` 或 `cd.common_noise(seed)` 可用其他亂數執行同樣的程序，用來看結果有多依賴那一組雜訊；這樣得到的結果就不再是 MATLAB 的結果。
- **MATLAB 的亂數產生器會停留在舊式模式。** 呼叫 `eemd` 之後，`rand` 和 `randn` 使用舊式的種子產生器。如果你自己的程式也要抽亂數，請在之後執行 `rng default`。`cd_verify` 和 `cd_run_examples` 會自行還原。
- **偶數長度的序列。** 最慢的一兩個模態可能取決於中央兩個樣本的平手，而平手由浮點捨入決定。兩種實作的處理都與編譯版篩分程式相同。但雜訊水準差一個位元仍可能改變這些模態：MATLAB 的 `0.05:0.05:1` 裡是 `0.35000000000000003`，不是字面上的 `0.35`。奇數長度不受影響。
- **`emd` 是工具箱自己的函式。** 工具箱在路徑上時，它的 `emd` 會排在 Signal Processing Toolbox 同名函式之前，而兩者的引數不同。1.0 版就是如此。
- **0.05 下限。** 某個 IMF 的兩個絕對強度都小於 0.05 時，程式會把兩個相對強度拉向 0.5。`cd_direction` 和 `cd.direction` 會標示這些列。
- **雜訊水準。** 論文方法一節給的準則是：在可分離性與洩漏都小於 0.05 的前提下，取可分離性最小者。`cd_choose_noise_level` 照字面套用這條準則。用在論文的範例上，Didinium–Paramecium 得到 0.35（與論文相同），另外兩對得到 1.00（論文使用 0.30）。

兩種實作相符，表示它們算的是同一件事；這並不說明某一筆資料的結果該如何解讀。

## 引用、授權與出處

使用時請引用上面的論文（`CITATION.cff`）。

工具箱採用 GNU General Public License 第 3 版（`LICENSE`），與 1.0 版相同。集成 EMD 程式（`eemd.m` 與編譯的 `emd`）來自國立中央大學數據分析方法研究中心（RCADA），附有其自身的聲明：僅供教育與學術用途。程式與資料的出處見 [NOTICE.md](NOTICE.md)，版本沿革見 [CHANGELOG.md](CHANGELOG.md)。
