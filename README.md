# APL Develop Tools

AOI（自動光學檢測）開發用的工具集合。目前包含七支 CLI：

| 工具 | 說明 |
| --- | --- |
| [`scripts/crop_images.py`](scripts/crop_images.py) | 依 AOI XML 批次裁切，可按元件欄位分組、重新命名及輸出來源對照表 |
| [`scripts/crop_components.py`](scripts/crop_components.py) | 依 Component Name 或 Type 清單篩選影像，從同名 XML 讀取 bbox 並裁切元件 |
| [`scripts/group_images.py`](scripts/group_images.py) | 將裁切後的影像依光源篩選，並依 Component Name 分類到子資料夾 |
| [`scripts/rotate_images.py`](scripts/rotate_images.py) | 依 pixel size 判斷方向，將影像統一旋轉為橫向或豎向 |
| [`scripts/yolo_classify.py`](scripts/yolo_classify.py) | 使用 Ultralytics YOLO detection／OBB 推論，依框與 label 規則分類保存到 OK/NG |
| [`scripts/summarize_yolo.py`](scripts/summarize_yolo.py) | 統計已輸出的 YOLO OK／NG 影像，匯出簡報用 PNG 圖表與 CSV |
| [`scripts/e2e_infer.py`](scripts/e2e_infer.py) | end-to-end 推論驗證：方向校正 → YOLO → HOAM 類別路由 → anomaly 模型 |

## 環境需求

- Python >= 3.12
- [uv](https://docs.astral.sh/uv/)
- Pillow >= 12.3.0（由 uv 自動安裝）
- Ultralytics >= 8.3.0（由 uv 自動安裝）
- PyTorch 與 torchvision（由 uv 自動安裝；Windows x64 使用 CUDA 13.0 版）
- `e2e_infer.py` 另外需要 `e2e` extra（anomalib、faiss-cpu 等）

## 安裝

```bash
uv sync
```

要跑 `e2e_infer.py` 時改用：

```bash
uv sync --extra e2e
```

### Windows CUDA

Windows x64 執行上述 `uv sync` 或 `uv sync --extra e2e` 時，會自動從
[PyTorch 官方 CUDA 13.0 套件來源](https://download.pytorch.org/whl/cu130)
安裝配對的 `torch` 與 `torchvision`，不需要另用 pip 安裝。macOS 與 Linux
使用原本的 PyPI 套件來源。

CUDA 推論需要 Turing（例如 RTX 20 系列）或更新架構的 NVIDIA GPU，
以及 R580 或更新的 NVIDIA 驅動程式，詳見
[CUDA 13.0 發行說明](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/)。
一般執行預編譯 PyTorch 套件不需要另外安裝 CUDA Toolkit。

在 Windows PowerShell 確認安裝與 GPU 可用性：

```powershell
uv run python -c "import torch; print('torch:', torch.__version__); print('CUDA:', torch.version.cuda); print('GPU available:', torch.cuda.is_available())"
```

`torch` 版本應帶有 `+cu130`，`CUDA` 應顯示 `13.0`；`GPU available: True`
代表可使用 CUDA。若為 `False`，請先用 `nvidia-smi` 確認 GPU 與驅動程式，
並檢查 GPU 是否受此 CUDA 版本支援。YOLO 推論可加上 `--device 0` 使用第一張 GPU。

參考：[uv 的 PyTorch 設定方式](https://docs.astral.sh/uv/guides/integration/pytorch/)
與 [PyTorch 官方版本配對](https://pytorch.org/get-started/previous-versions/)。

## crop_images.py

遞迴掃描 XML 目錄下的所有 `*.xml`，每個 XML 內含一或多個 `<Image>` 節點
（層級為 `root > Panel > Board > Component > CompImage > Image`）。每個節點帶有
一個 `PicPath` 與 `X1`/`Y1`/`X2`/`Y2` 區域座標。

對每個 `<Image>` 節點，程式會：

1. 以 `MAP` 路徑片段為錨點（anchor），把機台的 `PicPath` 還原成相對於
   image 目錄的路徑：

   ```
   MAP/{YYYYMMDD}/{StationID}/{ProductName}/{BoardID}/{Image}
   ```

   `BoardID` 允許含有空白。
2. 從 `<image-dir>/<相對路徑>` 讀取來源影像。
3. 裁切 `(X1, Y1, X2, Y2)` 區域。
4. 依所選的資料夾結構與命名格式保存；預設寫到
   `<output-dir>/<相同的相對路徑>`，保留原本的目錄結構與檔名。

### 基本用法

```bash
uv run scripts/crop_images.py \
    --xml-dir    ./XML \
    --image-dir  ./IMG \
    --output-dir ./OUT
```

先用 `--dry-run` 確認要裁切的內容，不會實際寫檔：

```bash
uv run scripts/crop_images.py -x ./XML -i ./IMG -o ./OUT --dry-run
```

### 參數

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `-x`, `--xml-dir` | （必填） | 遞迴搜尋 `*.xml` 的目錄 |
| `-i`, `--image-dir` | （必填） | 來源影像根目錄（內含 `MAP\...` 樹狀結構） |
| `-o`, `--output-dir` | （必填） | 輸出根目錄，須與來源影像根目錄不同 |
| `--output-layout` | `source` | 資料夾結構，見下表 |
| `--filename-format` | `original` | 原檔名或三種 JPEG 命名格式，見下表 |
| `--manifest CSV` | 無 | 選用的 `.csv` 來源對照表，僅記錄本次成功寫出的影像 |
| `--anchor` | `MAP` | 用來還原 `PicPath` 的路徑片段 |
| `--on-exists` | `suffix` | 輸出檔已存在時的處理方式：`suffix` / `skip` / `overwrite` |
| `--dry-run` | 關閉 | 只回報會裁切什麼，不寫檔 |
| `-v`, `--verbose` | 關閉 | DEBUG 等級日誌 |
| `-q`, `--quiet` | 關閉 | 只輸出 warning 與 error |

### 按 XML 元件欄位分組

資料夾結構與檔名格式是**獨立選項**，可以任意搭配。`CompName`、`Type`、
`PackageType` 取自每個 `Image` 所屬的最近一層 `Component`，保留 XML 原始值。
例如 `CompName="U5009_1"`、`Type="32-350177-01"`、`PackageType="IC"`：

| `--output-layout` | 輸出結構（相對於 output-dir） |
| --- | --- |
| `source` | 原始 `MAP/.../影像` 路徑 |
| `comp-name` | `U5009_1/影像` |
| `type` | `32-350177-01/影像` |
| `package-type` | `IC/影像` |
| `comp-type-package` | `U5009_1/32-350177-01/IC/影像` |

例如按 `Type` 分組，但保留原檔名：

```bash
uv run scripts/crop_images.py -x ./XML -i ./IMG -o ./BY_TYPE \
    --output-layout type
```

### 重新命名影像

| `--filename-format` | 檔名格式 |
| --- | --- |
| `original` | 保留來源檔名與副檔名 |
| `type-package-component` | `{Type}_{PackageType}_{Component Name}_{Pad ID}_{光源}.jpg` |
| `package-component` | `{PackageType}_{Component Name}_{Pad ID}_{光源}.jpg` |
| `type-component` | `{Type}_{Component Name}_{Pad ID}_{光源}.jpg` |

Pad ID 優先讀取 `Image` 的 `PadID`，其次讀取 `CompImage`、`Component`。
光源依相同層級順序讀取 `Light` 或 `LightSource`；欄位名稱忽略大小寫與 namespace。
若沒有這些欄位，才從來源檔名 `{Component Name}_{Pad ID}_{光源}` 取得，支援
`SolderLight`、`UniformLight`、`LowAngleLight`（忽略大小寫）及光源後的數字後綴。

Component Name 預設使用 XML `CompName`。只有來源檔名能確認
`CompName == {Component Name}_{Pad ID}` 時，才去除末尾的 Pad ID，避免重複。
例如 XML 的 `CompName="U5009_1"` 搭配 `U5009_1_SolderLight.jpg`，會取得
Component Name `U5009`、Pad ID `1`；資料夾仍使用完整的 `U5009_1`。
`IC_TOP_3_UniformLight_2.jpg` 也可解析為 `IC_TOP`、`3`、`UniformLight`。
若缺少 XML `CompName`，重新命名時的 Component Name 可以回退到檔名解析值，
但 `comp-name` 資料夾仍會明確標記為缺少 XML 欄位。

將資料夾分成 `CompName/Type/PackageType`，並使用完整的新檔名：

```bash
uv run scripts/crop_images.py -x ./XML -i ./IMG -o ./BY_COMPONENT \
    --output-layout comp-type-package \
    --filename-format type-package-component
```

上述例子的輸出是：

```text
BY_COMPONENT/U5009_1/32-350177-01/IC/32-350177-01_IC_U5009_1_SolderLight.jpg
```

三種重新命名模式會實際轉存為 RGB JPEG（quality 95），包含 PNG 等來源格式，
不只是修改副檔名。`original` 則維持目前的裁切存檔方式與副檔名。

所選結構或命名格式需要的欄位若缺少，會使用 `_missing_CompName`、
`_missing_Type`、`_missing_PackageType`、`_missing_PadID`、`_missing_Light`
等標記，記錄 warning 並增加 `missing_metadata`，仍繼續裁切。
未使用的欄位缺少時不會告警。
XML 欄位中的斜線、冒號、控制字元等會替換成 `_`；無法構成有效名稱時使用
`_invalid_{欄位}`，Windows 保留名稱會加前置 `_`。對照表保留未清理的原始值。

新檔名的 `Type`／`PackageType` 前綴會被目前的 `group_images.py` 當作
Component Name 的一部分。人工檢查時可直接使用這支程式分好的資料夾。
若使用 PyTorch ImageFolder 訓練，第一層資料夾會作為類別；請依模型目標選擇
分組方式，或在人工確認後重新整理為最終類別目錄。

### 來源對照表

加上 `--manifest` 可以產生 UTF-8 CSV（含 BOM，方便用 Excel 開啟）：

```bash
uv run scripts/crop_images.py -x ./XML -i ./IMG -o ./BY_TYPE \
    --output-layout type --filename-format package-component \
    --manifest ./BY_TYPE/manifest.csv
```

每列記錄本次成功寫出的影像：來源 XML／影像、相對來源路徑、最終輸出路徑
（包含同名檔後綴）、原始 `CompName`／`Type`／`PackageType`、Component Name、
Pad ID、光源、BoardSN、Board 的 imulti，以及正規化並限制在影像邊界內的裁切座標。
`missing_fields` 列出所選輸出模式缺少的欄位。
失敗或 `--on-exists skip` 跳過的影像不列入。

**每次執行會覆蓋指定的 CSV，只保留本次成功寫出的紀錄**，可為不同執行指定不同
CSV 檔名；`--on-exists` 僅控制影像。`--dry-run` 會顯示預計輸出路徑，
不寫影像、對照表或建立輸出目錄。

### 輸入格式的容錯

- `PicPath`、`X1`…`Y2` 不論是寫成 XML **attribute** 或 **子元素**都能讀取。
- 欄位名稱比對忽略**大小寫**與 **XML namespace**。
- `PicPath` 支援 Windows（`\`）與 POSIX（`/`）兩種分隔符。
- 錨點比對忽略大小寫；在 case-sensitive 的檔案系統上，找不到完全相符的路徑時
  會逐層以忽略大小寫的方式尋找來源檔。
- 座標會自動正規化（`X1 > X2` 也沒問題）並裁切（clamp）到影像邊界內。

### 檔名衝突處理

**同一次執行**中，兩個不同的區域永遠不會互相覆蓋：若某個輸出路徑在這次執行中
已經產生過，後續的裁切一律加上 `_1`、`_2`… 編號後綴。

`--on-exists` 只作用在**先前執行**就已存在於磁碟上的檔案：

- `suffix`（預設）— 加上編號後綴，保留舊檔。
- `skip` — 跳過，不重新產生。
- `overwrite` — 覆蓋既有檔案。

### 錯誤處理

單一節點或單一檔案的問題只會被記錄並計數，不會中斷整批執行。結束時會輸出統計：

```
INFO Done. Summary:
  xml_files         : 1     # 成功解析的 XML 檔數
  xml_errors        : 0     # 無法解析的 XML 檔數
  image_nodes       : 6     # 掃到的 <Image> 節點數
  written           : 3     # 已寫出的裁切圖（dry-run 時為「將會寫出」）
  skipped_existing  : 0     # 因輸出已存在而跳過
  no_pic_path       : 0     # 沒有 PicPath 的節點
  no_anchor         : 1     # PicPath 中找不到錨點片段
  missing_source    : 1     # 找不到來源影像
  bad_region        : 1     # 座標缺漏、非數值或區域為空
  missing_metadata  : 0     # 所選輸出模式所需欄位缺少的影像數
  read_errors       : 0     # 無法讀取或裁切的來源影像
```

離開碼（exit code）：成功為 `0`（找不到任何 XML 檔也是 `0`），
`--xml-dir` 或 `--image-dir` 不存在、輸入與輸出目錄相同、manifest 副檔名不是
`.csv` 時為 `2`；對照表寫入失敗時為 `1`。單張影像的錯誤延續目前行為，
以日誌與統計回報，整批仍回傳 `0`，請檢查統計內容。

## crop_components.py

輸入根目錄可包含 `XML`、`MAP`、`NG` 資料夾，或多個內層的機台匯出目錄。
可用 `--component-list` 依 Component Name 篩選，或用 `--type-list` 依 XML
`Component` 的 `Type` 篩選，兩者必須擇一。清單是 UTF-8 txt 檔，每行一個值
（支援 BOM，空白行與重複值會忽略）。支援兩種影像檔名：

```
{數字代號}_{時間戳}_{日期}_{機台編號}_{component}_{小板號}_{component}_{小板號}_{光源}.jpg
{component}_{小板號}_{光源}.jpg
```

Component Name 模式會用清單中的名稱解析檔名，因此名稱本身可以含底線。符合清單的影像
會透過 XML `PicPath` 對應 `MAP` 影像，或依檔名 stem 尋找同名 `.xml`，
再從以下階層尋找資料：

```
Panel > Board > Component[CompName="{component}_{小板號}"]
  > CompImage > Image[X1, Y1, X2, Y2]
```

座標會正規化並限制在影像邊界內。輸出會保留相對於輸入根目錄的路徑，例如
`<input>/NG/a.jpg` 會寫成 `<output>/NG/a.jpg`。

### 基本用法

```bash
uv run scripts/crop_components.py \
    --input-dir ./DATA \
    --component-list ./components.txt \
    --output-dir ./CROPPED
```

預設會遞迴搜尋輸入目錄內的 XML（包含內層 `T1Post_XML/XML`）；也可以另外指定：

```bash
uv run scripts/crop_components.py -i ./DATA -c ./components.txt \
    -o ./CROPPED --xml-dir ./OTHER_XML
```

建議先驗證檔名、XML 對應及 bbox，不實際寫檔：

```bash
uv run scripts/crop_components.py -i ./DATA -c ./components.txt \
    -o ./CROPPED --dry-run
```

### 依 Type 清單篩選

例如 `types.txt` 每行放一個 XML `Component.Type` 值：

```text
32-350177-01
32-350178-01
```

```bash
uv run scripts/crop_components.py -i ./DATA --type-list ./types.txt -o ./CROPPED
```

Type 模式會先讀取 XML，再找出影像所屬的 `Component`：`MAP` 資料透過
XML `Image.PicPath`（或 `CompImage.PicPath`）對應，其他資料使用同名 XML
與 `CompName`。只有**對應影像之 Component 的 Type** 在清單中才會裁切；
同一份 XML 內其他影像的 Type 符合，不會使這張影像被選入。Type 不在清單中或缺少時會跳過，
計入 `not_requested`。Type 可寫成 XML attribute 或直接子元素，欄位名稱比對
忽略大小寫與 namespace；值預設精確比對，加上 `--ignore-case` 可忽略值的大小寫。

輸出仍保留來源相對路徑。可搭配 `--dry-run` 先驗證，不建立輸出資料夾。

### 機台 MAP 資料與短檔名

例如 `MAP/20261001/T1/7043-120095-01B/20261001 235938T1/L25_1_SolderLight.jpg`，
可直接使用 `--type-list`，不需要加上時間等前綴或重新命名 XML：

```powershell
uv run scripts/crop_components.py -i ./data/1001/T1Post_XML -t ./types.txt -o ./CROPPED --dry-run
```

也可以把 `-i` 指向包含多份匯出資料的上層目錄。移除 `--dry-run` 即可實際裁切。
程式會忽略 XML `PicPath` 中機台的磁碟與根目錄前綴，從最後一個 `MAP` 目錄開始
比對完整相對路徑，包含日期、站別、產品與板子目錄。路徑中的空白、Windows 分隔符
與大小寫差異均可處理，不會只憑檔名把不同板子的影像混在一起。

同一影像在多份 XML 中出現相同 `CompName`、`Type` 與 bbox 時只裁切一次；
不同 bbox 會分別輸出，後續檔名加上 `_1`、`_2` 等尾碼。`selected` 計算選入的影像數，
`written` 計算裁切輸出數，因此一張影像有多個區域時 `written` 可大於 `selected`。

### 參數

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `-i`, `--input-dir` | （必填） | 影像與 `XML` 所在的輸入根目錄 |
| `-c`, `--component-list` | 與 `--type-list` 擇一 | UTF-8 txt，每行一個 Component Name |
| `-t`, `--type-list` | 與 `--component-list` 擇一 | UTF-8 txt，每行一個 XML `Component.Type` 值 |
| `-o`, `--output-dir` | （必填） | 裁切結果目錄，保留來源相對路徑 |
| `-x`, `--xml-dir` | `<input-dir>` | XML 搜尋根目錄，遞迴搜尋，排除輸出目錄 |
| `--ext` | 常見影像格式 | 要掃描的影像副檔名 |
| `--ignore-case` | 關閉 | Component Name、XML `CompName` 與 `Type` 值忽略大小寫 |
| `--on-exists` | `suffix` | 已存在時：`suffix` / `skip` / `overwrite` |
| `--dry-run` | 關閉 | 只驗證與回報，不寫檔 |
| `-v`, `--verbose` | 關閉 | DEBUG 等級日誌 |
| `-q`, `--quiet` | 關閉 | 只輸出 warning 與 error |

使用同名 XML 時，如果同一個 Component 下有多個 `Image`，程式會優先比對 `PicPath`、`FileName`
等欄位中的影像檔名，其次比對光源欄位；仍無法唯一判定時會跳過，避免使用錯誤 bbox。
任一已選影像因缺 XML、缺 Component、bbox 無效或讀寫失敗時，整批仍會繼續，最後
回傳離開碼 `1`；輸入路徑／清單無效時為 `2`，全部成功時為 `0`。
Type 模式必須先讀取 XML 才能決定是否選入，因此無法找到或解析 XML、
無法辨識影像所屬 Component 或 Image 節點時也會回報錯誤並回傳 `1`。

## group_images.py

遞迴掃描 image 目錄（通常就是 `crop_images.py` 的輸出）下的所有影像，依檔名判斷
光源、篩選出指定光源的影像，再依 Component Name 分類複製到子資料夾。

檔名規則為：

```
{Component Name}_{Pad ID}_{光源}.jpg
```

光源為 `SolderLight` 或 `UniformLight`。輸出結構：

```
<output-dir>/{Component Name}/{檔名}            # 指定單一光源
<output-dir>/{光源}/{Component Name}/{檔名}      # --light all
```

來源影像一律是**複製**，不會搬移或刪除。

### 基本用法

```bash
uv run scripts/group_images.py \
    --image-dir  ./OUT \
    --output-dir ./GROUPED \
    --light SolderLight
```

先用 `--dry-run` 確認分類結果，不會實際寫檔：

```bash
uv run scripts/group_images.py -i ./OUT -o ./GROUPED -l SolderLight --dry-run
```

兩種光源一次分好（會多一層光源資料夾）：

```bash
uv run scripts/group_images.py -i ./OUT -o ./GROUPED -l all
```

### 參數

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `-i`, `--image-dir` | （必填） | 遞迴搜尋影像的目錄 |
| `-o`, `--output-dir` | （必填） | 輸出根目錄，每個 component 一個子資料夾 |
| `-l`, `--light` | （必填） | `SolderLight` / `UniformLight` / `all`，忽略大小寫 |
| `--ext` | `.jpg .jpeg .png .bmp .tif .tiff` | 要掃描的副檔名 |
| `--on-exists` | `suffix` | 輸出檔已存在時的處理方式：`suffix` / `skip` / `overwrite` |
| `--dry-run` | 關閉 | 只回報會複製什麼，不寫檔 |
| `-v`, `--verbose` | 關閉 | DEBUG 等級日誌 |
| `-q`, `--quiet` | 關閉 | 只輸出 warning 與 error |

### 檔名解析的容錯

- 光源比對忽略**大小寫**，且是**由右往左**找，因此 `crop_images.py` 加上的
  `_1`、`_2` 編號後綴（`C1_1_SolderLight_1.jpg`）仍能正確解析。
- Component Name 允許含底線：`U5_A_3_UniformLight.jpg` 會解析成
  component `U5_A`、pad `3`。
- 檔名不符規則（找不到光源、或前面不足以構成 `{Component}_{Pad}`）只會記錄
  warning 並計入 `unparsed`，不會中斷整批執行。
- 若 `--output-dir` 位於 `--image-dir` 之內，掃描時會自動排除輸出目錄，重跑不會
  把自己複製出來的檔案再分類一次。

### 檔名衝突處理

不同 board／日期底下可能有**同名**的裁切圖（例如兩塊板子都有
`C1_1_SolderLight.jpg`），而分類後它們會落在同一個 component 資料夾。

規則與 `crop_images.py` 一致：同一次執行中，兩個不同的來源檔永遠不會互相覆蓋，
後來者一律加上 `_1`、`_2`… 編號後綴；`--on-exists` 只作用在**先前執行**就已存在
於磁碟上的檔案（`suffix` / `skip` / `overwrite`）。

> **注意**：預設的 `suffix` 在重跑時會把整批影像再複製一份（因為同名檔已存在，
> 就會全部加後綴）。要重跑請用乾淨的 `--output-dir`，或加上 `--on-exists skip`。

### 統計

```
INFO Done. Summary:
  images_seen       : 10    # 掃到的影像檔數
  copied            : 6     # 已複製（dry-run 時為「將會複製」）
  skipped_existing  : 0     # 因輸出已存在而跳過
  other_light       : 3     # 光源不是指定的那一種
  unparsed          : 1     # 檔名不符命名規則
  copy_errors       : 0     # 複製失敗
```

離開碼（exit code）：成功為 `0`（找不到任何影像也是 `0`），
`--image-dir` 不存在時為 `2`。

## rotate_images.py

依影像實際 pixel size 判斷方向：`width > height` 是橫向（landscape），
`height > width` 是豎向（portrait）。選擇目標方向後，不符合的影像會旋轉 90°，
已符合方向及正方形影像則原樣複製到輸出路徑。判斷不採用 EXIF 顯示方向。

輸入可以是單一影像，也可以是資料夾；資料夾會遞迴搜尋並在輸出目錄保留相對路徑。

### 將資料夾內影像統一為橫向

```bash
uv run scripts/rotate_images.py \
    --input ./IMAGES \
    --output-dir ./LANDSCAPE \
    --target landscape
```

### 將單一影像統一為豎向

```bash
uv run scripts/rotate_images.py \
    --input ./photo.jpg \
    --output-dir ./PORTRAIT \
    --target portrait
```

先用 `--dry-run` 查看每張影像的 pixel size 與預計動作：

```bash
uv run scripts/rotate_images.py \
    -i ./IMAGES -o ./ROTATED -t landscape --dry-run
```

### 參數

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `-i`, `--input` | （必填） | 單一影像，或要遞迴搜尋的資料夾 |
| `-o`, `--output-dir` | （必填） | 輸出目錄；資料夾輸入會保留相對目錄結構 |
| `-t`, `--target` | （必填） | `landscape`（橫向）或 `portrait`（豎向） |
| `--rotation` | `clockwise` | 需要旋轉時採順時針或逆時針：`clockwise` / `counterclockwise` |
| `--ext` | `.jpg .jpeg .png .bmp .tif .tiff .webp` | 資料夾模式要掃描的副檔名 |
| `--on-exists` | `suffix` | 輸出檔已存在時：`suffix` / `skip` / `overwrite` |
| `--dry-run` | 關閉 | 只檢查與回報，不寫入檔案 |
| `-v`, `--verbose` | 關閉 | DEBUG 等級日誌 |
| `-q`, `--quiet` | 關閉 | 只輸出 warning 與 error |

正方形影像（`width == height`）旋轉 90° 後方向不變，因此會原樣複製，並在統計的
`square` 欄位中顯示。無法讀取或寫入任一影像時，程式會繼續處理其餘檔案，最後以
離開碼 `1` 結束；輸入路徑無效時為 `2`，全部成功時為 `0`。

## yolo_classify.py

使用 Ultralytics YOLO detection 或 OBB（旋轉框）模型遞迴推論影像，
依判定結果存到 `OK` 或 `NG` 資料夾。模型任務由 Ultralytics 自動辨識，
不需要另外指定 OBB 開關。
每個最終分類會同時保存畫有 bbox、label 與 confidence 的推論效果圖，以及可匯入
CVAT review 的未標註影像與 Pascal VOC XML。

### 判定規則

影像必須同時符合以下條件才是 OK：

1. `--ok-label` 去除重複框後的物件數量等於 `--ok-count`。
   使用 `--skip-ok-count` 時不限固定數量，但仍至少要有 1 個 OK 框。
2. 去重後至少一個 OK 物件的中心位於影像中央區域；重複框使用信心最高的框。
   其餘鄰近物件可在中央區域之外，但仍接受間距與其他已啟用的幾何檢查。
3. 其他 label 的框與用於缺陷比對的 OK 框之間沒有重疊面積。
4. 若啟用 OBB 幾何門檻，角度、中心距離與物件最短邊距也都必須合格。

缺陷框與任一用於比對的 OK 框只要有重疊面積就判 NG，部分重疊與完整包含都算。
框只在邊或角接觸時，交集面積為零。OBB 模型使用旋轉框的實際四個頂點計算交集。
預設使用所有原始 OK 框比對缺陷。啟用 `--ok-max-center-distance` 時，只使用框中心與影像中心
距離在上限內的原始 OK 框。若完全沒有偵測到 OK label，但有其他 label，仍直接判為 NG。
若有多個有效 NG label，影像放在 class id 最小的 label 子資料夾。

程式會先依 **IoU**（交集面積 ÷ 聯集面積）去除同一物件的重複 OK 框，再檢查數量、
中央位置與 OBB 幾何門檻；此步驟與固定數量檢查獨立，`--skip-ok-count` 也會執行。
依信心分數由高到低分組，同組內每一對框的 IoU 都必須大於等於 `--ok-overlap-iou`
（預設 `0.80`），每組只保留信心最高的框作為代表，代表框依原偵測順序排列。
一般框使用矩形 IoU，OBB 使用旋轉框實際多邊形的 IoU。
分開的物件、只有部分重疊的物件仍分開檢查；若 A 與 B、B 與 C 達到門檻，但 A 與 C
未達門檻，也不會把三個框全部合併。`--ok-overlap-iou 0` 可關閉所有模式的去重。

缺陷重疊檢查使用去重前符合上述條件的 OK 框，效果圖與 XML 也保留所有模型 detection。
日誌會記錄原始／去重後的 OK 數量與 IoU 門檻，方便確認重複框處理。

輸出結構：

```text
<output-dir>/
├── OK/
│   ├── inference/
│   │   └── image.jpg     # 畫有 YOLO 偵測結果
│   └── original/
│       ├── image.jpg     # 送入模型的未標註影像
│       └── image.xml     # Pascal VOC annotation
└── NG/
    ├── scratch/          # NG label 名稱
    │   ├── inference/
    │   │   └── image.jpg
    │   └── original/
    │       ├── image.jpg
    │       └── image.xml
    ├── _ok_rule/         # OK 數量或中心位置不符，且沒有有效 NG label
    └── _no_detection/    # 完全沒有 detection
```

XML 會包含該張影像的所有模型 detection（不只影響 OK/NG 判定的框），方便在
CVAT 逐框 review、修正或補標。完全沒有 detection 時仍會產生不含 `<object>` 的
有效 Pascal VOC XML。當檔名衝突且使用預設 `--on-exists suffix` 時，效果圖、原圖
與 XML 會套用相同流水號，維持配對關係。

OBB 的推論效果圖會畫出旋轉框。Pascal VOC XML 的 `<bndbox>` 使用各旋轉框的
**水平外接矩形**，同一個物件另存擴充欄位 `<robndbox>` 供旋轉裁切使用。

### 依 VOC 標籤裁切左右兩側

```bash
uv run python scripts/crop_voc_sides.py \
    -i ./out/OK/original -o ./side_crops --label good --preview-dir ./previews
```

`-i` 可指定單一 XML 或遞迴搜尋的目錄。標籤名稱區分大小寫，可重複指定
`--label`。預設在 XML 同目錄依 `<filename>` 尋找原圖，找不到時改用與 XML
同名的唯一影像。影像另存時可用 `--image-dir` 指定相同子目錄結構的根目錄。

選用 `--preview-dir ./previews` 時，每份有裁切結果的 XML 會另存一張原尺寸預覽圖，
例如 `previews/part_preview.png`。青色框表示左側裁切範圍，橘色框表示右側。
同張圖的所有符合物件會一起標示，旋轉框保留原圖角度，超出原圖的部分不顯示。
省略此參數就只輸出裁切圖。

每個符合的物件輸出兩張 PNG，保留相對目錄。例如 `part.xml` 的第 2 個物件
會產生 `part_0002_left.png` 和 `part_0002_right.png`。重跑會覆寫同名檔案。
正方形中心位於框的左右邊中點，邊長為框高（四捨五入至整數像素），超出原圖補黑。

- 一般 `bndbox` 採用本專案的像素邊界座標，邊長為 `ymax - ymin`。
- 優先使用 `robndbox` 的 `cx, cy, w, h, angle`，沿框的寬度方向取兩端並轉正。
  本專案匯出的 OBB 以長軸為寬度方向。角度由水平向右順時針計算，預設為弧度。
  外部檔若使用度數，請加 `--angle-unit deg`。也支援 `bndbox/angle`，
  此時四個邊界值須描述旋轉前的矩形。
- 舊版 XML 若只有水平外接矩形，只能水平裁切。要保留角度，請用新版
  `yolo_classify.py` 重新匯出 OBB。

### OBB 角度、中心距離與物件間距

OBB 模型會自動量測每個計入數量的 OK 物件，並在日誌與分類目錄下的
`measurements/<影像檔名>.json` 保存數值。距離單位均為推論來源影像的 **pixel（px）**，
不以 `--imgsz` 的縮放尺寸計算，也不換算為實際毫米。

- **角度**：使用旋轉框長邊相對水平向右的角度，影像座標的順時針為正，
  輸出範圍為 `[-90°, 90°)`，水平為 `0°`、垂直為 `-90°`。
  從四角重算長軸，避免模型寬／高互換時角度改變 90°，
  參見 [Ultralytics OBB 輸出說明](https://docs.ultralytics.com/tasks/obb/#results-output)。
  完全正方形以較接近水平的軸作為基準；接近正方形的框可能因長短邊交換而改變角度。
- **中心距離**：框中心到影像中心 `(width / 2, height / 2)` 的歐氏距離。
  JSON 另存中心座標及有正負號的 `offset_x_px`、`offset_y_px`（右／下為正）。
- **物件間距**：計算所有 OK 框兩兩之間的最短距離，包含邊中段到頂點的距離，
  使用實際旋轉框，而非水平外接矩形或兩物件中心距離。
  相交、接觸、互相包含均視為 `0 px`；只有一個 OK 物件時，最小邊距為 `null`。

新增門檻預設關閉，只量測、不因新增條件判 NG。例：要求兩個水平 OK 物件，
角度允許偏差 5°、各自離影像中心最多 100 px、框與框之間至少 10 px：

```bash
uv run scripts/yolo_classify.py \
    --model ./best-obb.pt --source ./IMAGES --output-dir ./RESULTS_OBB \
    --ok-label component_ok --ok-count 2 \
    --ok-angle-target 0 --ok-angle-tolerance 5 \
    --ok-max-center-distance 100 --ok-min-edge-distance 10
```

角度偏差大於容許值、中心距離大於上限，或**任一對**物件邊距小於下限，該張影像會判 NG。
等於門檻時合格；數值比較容許 `1e-6` 的浮點誤差。未指定的門檻不檢查。
角度以 180° 為週期，例如 `89°` 和 `-89°` 相差 2°；OBB 角度無法辨別元件旋轉 180° 的反向。
垂直物件可設定 `--ok-angle-target 90`。`--ok-min-edge-distance 0` 允許框接觸或重疊；
要將這些情況判 NG，請設定正值。

`--center-tolerance` 中央區域規則仍同時生效，但只要求至少一個去重後的 OK 物件中心符合。
`--ok-max-center-distance` 逐一檢查去重後的 OK 物件，也限定哪些原始 OK 框用於比對缺陷。
若希望只使用此距離上限來限制中心位置，
可設為 `--center-tolerance 0.5`。這些幾何門檻僅支援 OBB，套用到一般 detection 模型會回報設定錯誤。

所有數量模式都會先執行前述重複框處理，只量測每組信心最高的代表框，
不會把同一物件重複框的 `0 px` 間距當成不同物件過近。`--ok-count` 檢查的是去重後的數量。
原圖、效果圖與 VOC XML 仍保留所有 detection。

若允許不固定數量的 OK 框，只要求至少 1 個、且任兩框至少相隔 10 px，可使用：

```bash
uv run scripts/yolo_classify.py \
    --model ./best-obb.pt --source ./IMAGES --output-dir ./RESULTS_OBB \
    --ok-label component_ok --skip-ok-count \
    --ok-overlap-iou 0.8 --ok-min-edge-distance 10 --center-tolerance 0.25
```

`--skip-ok-count` 與 `--ok-count` 必須擇一，不能同時使用。此模式下沒有 OK 框仍判 NG；
去重後只有 1 個 OK 物件時沒有配對，略過間距檢查；2 個以上則檢查所有不同物件的配對。
例如兩個 IoU 約 99% 的框會保留信心較高的框，JSON 記錄 `raw_ok_count: 2`、
`effective_ok_count: 1`、`pairs: []`、`min_edge_distance_px: null`，不因重複框判為間距不足。
`--center-tolerance 0.25` 要求至少一個 OK 物件的中心位於影像中央 50% 區域。
若主物件符合，鄰近元件即使靠近影像邊緣也不會單因中央位置判 NG；但仍參與所有間距配對。
全部 OK 物件的中心都在中央區域外時仍判 NG。`0.5` 可將允許區域放寬到整張影像。
其他 label 與用於比對的 OK 框有重疊面積時，仍會判 NG。

JSON 的 `measurements.objects` 包含各物件的四角座標、角度、相對目標角度的偏差及中心距離；
`measurements.pairs` 包含每一對物件的最短邊距，`min_edge_distance_px` 是全圖最小值。
物件編號由 1 開始，依重複框處理後的 OK detection 順序排列。
報告同時記錄原始／有效 OK 數量、判定結果、理由與當次門檻。
因角度、中心距離或間距不符且沒有有效缺陷類別時，影像存入 `NG/_ok_rule/`。
檔名衝突時 JSON、原圖、效果圖與 XML 會使用相同尾碼；`--dry-run` 僅在日誌顯示量測，不寫出檔案。

### 基本用法

例如模型中的 `component_ok` 必須出現一次：

```bash
uv sync
uv run scripts/yolo_classify.py \
    --model ./best.pt \
    --source ./IMAGES \
    --output-dir ./RESULTS \
    --ok-label component_ok \
    --ok-count 1
```

訓練前若有將豎圖轉成橫圖，推論時可加上 `--auto-rotate-landscape`：

```bash
uv run scripts/yolo_classify.py -m ./best.pt -s ./IMAGES -o ./RESULTS \
    --ok-label component_ok --ok-count 1 --auto-rotate-landscape
```

啟用後會依實際像素寬高判斷，只有高度大於寬度的影像才會在推論前旋轉 90°。
預設順時針，若訓練前處理採逆時針，請加上 `--rotation counterclockwise`。
旋轉在暫存副本上進行。已旋轉的影像會在 `original/` 保存對應的橫向副本，
讓推論效果圖、XML 和 OBB 量測使用同一方向。

使用自行訓練的 OBB 模型時，沿用相同參數即可，`--ok-label` 須對應該模型的類別名稱：

```bash
uv run scripts/yolo_classify.py \
    --model ./best-obb.pt \
    --source ./IMAGES \
    --output-dir ./RESULTS_OBB \
    --ok-label component_ok \
    --ok-count 1
```

重複 OK 框判定預設啟用，不需要改動原指令。若希望更寬鬆，可降低門檻，例如：

```bash
uv run scripts/yolo_classify.py -m ./best-obb.pt -s ./IMAGES -o ./RESULTS \
    --ok-label component_ok --ok-count 1 --conf 0.25 --ok-overlap-iou 0.70
```

門檻越高，越要求框幾乎一致才計為同一個物件；設為 `0` 可關閉去重，直接使用原始 OK 框。
此參數只作用於推論後的 OK/NG 判定，與 YOLO 推論階段的 `--iou`（NMS 門檻）分開。

`--center-tolerance 0.25`（預設）代表至少一個去重後的 OK bbox 中心點必須位於影像寬與高的中央
50% 區域，同一個框的 X、Y 都必須符合。其餘 OK 物件可位於區域外；
成功的判定理由會列出 OK 物件總數與符合中央區域的數量。若要更嚴格限制在中央 20%，可設為 `0.10`：

```bash
uv run scripts/yolo_classify.py -m ./best.pt -s ./IMAGES -o ./RESULTS \
    --ok-label component_ok --ok-count 1 --center-tolerance 0.10
```

只推論並顯示每張圖的判定，不輸出結果檔案：

```bash
uv run scripts/yolo_classify.py -m ./best.pt -s ./IMAGES -o ./RESULTS \
    --ok-label component_ok --ok-count 1 --dry-run
```

### 主要參數

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `-m`, `--model` | （必填） | detection／OBB 的 `.pt` 模型路徑或 Ultralytics 模型名稱 |
| `-s`, `--source` | （必填） | 單一影像或要遞迴搜尋的目錄 |
| `--auto-rotate-landscape` | 關閉 | 推論前將豎圖旋轉為橫圖 |
| `--rotation` | `clockwise` | 啟用自動旋轉時的旋轉方向，亦可指定 `counterclockwise` |
| `-o`, `--output-dir` | （必填） | 輸出根目錄；分類下建立 `inference/`、`original/` |
| `--ok-label` | （必填） | 模型中代表 OK 的完整 label name，區分大小寫 |
| `--ok-count` | 與 `--skip-ok-count` 擇一 | 去重後必須偵測到的精確 OK 物件數量，至少為 1 |
| `--skip-ok-count` | 關閉 | 不限固定 OK 數量，但至少要有 1 個；保留去重與其他檢查 |
| `--ok-overlap-iou` | `0.80` | 所有數量模式都先依此 IoU 門檻去除重複框，每組保留信心最高者；`0` 關閉 |
| `--center-tolerance` | `0.25` | 至少一個去重後的 OK bbox 中心須符合此水平、垂直容許比例 |
| `--ok-angle-target` | `0` | OBB OK 框預期長軸角度，單位 degree，以 180° 為週期 |
| `--ok-angle-tolerance` | 關閉 | 與目標角度的最大允許偏差，範圍 0–90° |
| `--ok-max-center-distance` | 關閉 | OBB OK 框中心到影像中心的最大距離，單位 px。只用上限內的 OK 框比對缺陷 |
| `--ok-min-edge-distance` | 關閉 | 任兩個 OBB OK 框的最小允許間距，單位 px |
| `--conf` | `0.25` | YOLO confidence threshold |
| `--iou` | `0.7` | YOLO NMS IoU threshold |
| `--imgsz` | `640` | 推論影像尺寸 |
| `--device` | 自動 | 例如 `cpu`、`mps` 或 CUDA device `0` |
| `--max-det` | `300` | 每張影像最大 detection 數 |
| `--on-exists` | `suffix` | 已存在時：`suffix` / `skip` / `overwrite` |
| `--dry-run` | 關閉 | 執行推論與分類，但不輸出結果檔案 |

單張影像推論或儲存失敗不會中斷整批工作，最後離開碼為 `1`；來源／模型／label
無效時為 `2`；全部成功時為 `0`。

## summarize_yolo.py

傳入 `yolo_classify.py` 的 `--output-dir`，即可統計已輸出的影像。直接執行時會提示輸入路徑，
也可用 `--input` 指定路徑：

```bash
uv run scripts/summarize_yolo.py
uv run scripts/summarize_yolo.py --input "./YOLO OUT" --output-dir ./REPORT
```

預設輸出到 `<input>/report/`，圖表是可插入 PowerPoint 的 300 dpi PNG：

| 檔案 | 內容 |
| --- | --- |
| `ok_ng_overview.png` | 總張數、OK／NG 張數及各自占總判定張數的百分比 |
| `ng_breakdown.png` | NG 子類別按張數排序，標示張數和占全部 NG 的百分比 |
| `summary.csv` | OK／NG 彙總和 NG 子類別明細，含占全部影像及占 NG 的百分比欄位 |

同一分類內的 `original/` 和 `inference/` 同名影像只計一次，XML 與 JSON 資料會略過。
也支援直接放在 `OK/` 或 `NG/` 下的影像。只有其中一類時，另一類記為 0。
若推論時用了自訂副檔名，可加 `--ext` 指定相同的清單。
統計範圍是資料夾中現有的影像，做單批簡報時請使用該批專用的推論輸出目錄。
同一報告目錄再次執行時會更新上述三個檔案。

## e2e_infer.py

把 APL 的四個推論步驟串成一支程式，並輸出可逐張檢查的驗證報告。

### 流程

```text
1. 光源篩選   讀取影像或資料夾，依 --light 選出指定光源的影像（預設 all 不篩選）
   方向校正   依 pixel size 判斷方向，把直的轉成橫的
2. YOLO 閘門  套用 yolo_classify.py 的 OK/NG 規則與複判素材輸出
              NG -> <output-dir>/NG/<label>/ 後結束；OK -> 進入下一步
3. 類別路由   anomaly_dino / patchcore：用訓練好的 HOAMV2 KNN index 判斷類別
              anomaly_dino 會先裁切 YOLO OK bbox，HOAM 與異常模型皆使用該 crop
              dinomaly：跳過（單一模型涵蓋所有類別）
4. 異常推論   以該類別對應的 anomalib checkpoint 推論
              -> <output-dir>/anomaly/[<class>/]<OK|NG>/
```

輸出結構：

```text
<output-dir>/
├── OK/                       # 只有加上 --save-ok-annotated 才會產生
│   ├── inference/image.jpg
│   └── original/image.jpg + image.xml
├── NG/<label>/               # 與 yolo_classify.py 相同的 CVAT 複判結構
│   ├── inference/image.jpg        # 畫上 bbox 的結果
│   └── original/image.jpg + image.xml
├── anomaly/
│   └── R1005/                # 有做類別路由時才有這層
│       ├── OK/
│       └── NG/
│           ├── image.jpg          # 實際送進模型的影像
│           └── image_result.png   # 原圖 | heat-map | pred mask
├── report.json               # 執行參數、統計、每張影像的完整軌跡
├── report.csv                # 同上，方便用 Excel 檢視
└── _work/                    # 旋轉影像、anomaly_dino 的 YOLO crop 與 anomalib symlink
```

`report.csv` 每列記錄一張影像走過的每一站：方向、是否旋轉、YOLO 判定、OK bbox/crop 與理由、
HOAM 類別、使用的 checkpoint、anomaly score 與判定、以及所有輸出路徑。
OBB 模型也會記錄 `yolo_measurements`：`report.json` 使用結構化資料，`report.csv` 的欄位使用 JSON 字串。
量測座標以方向校正後、實際送入 YOLO 的影像為準。`e2e_infer.py` 支援與 `yolo_classify.py`
相同的四個 OBB 幾何參數；複判素材有寫出時也會一併保存 `measurements/<檔名>.json`。

### 安裝

這支程式需要 anomalib 與 HOAM 的相依套件，屬於選用的 `e2e` extra：

```bash
uv sync --extra e2e
```

HOAM 本身不透過套件安裝，執行時用 `--hoam-root` 指向 HOAM repo 即可
（程式會把 `<hoam-root>/src` 加進 `sys.path`）。

### 基本用法

dinomaly：不做類別路由，`--anomaly-model-dir` 直接放 checkpoint。

```bash
uv run scripts/e2e_infer.py \
    --input ./IMAGES --output-dir ./RESULTS \
    --yolo-model ./models/yolo/best.pt \
    --ok-label component_ok --ok-count 1 \
    --anomaly-model dinomaly \
    --anomaly-model-dir ./models/dinomaly
```

patchcore / anomalydino：先用 HOAM 判類別，再挑對應資料夾底下的模型。

```bash
uv run scripts/e2e_infer.py \
    --input ./IMAGES --output-dir ./RESULTS \
    --yolo-model ./models/yolo/best.pt \
    --ok-label component_ok --ok-count 1 \
    --anomaly-model patchcore \
    --anomaly-model-dir ./models/patchcore \
    --anomaly-image-size 256 \
    --hoam-root ../HOAM \
    --hoam-model-path ./models/hoam/best.pt
```

此時 `--anomaly-model-dir` 的結構是每個類別一個子資料夾，名稱要和 HOAM 的
類別名稱一致；每個子資料夾底下遞迴尋找 `*.ckpt`，取最新的一個：

```text
./models/patchcore/
├── R1005/.../model.ckpt
└── C0402/.../model.ckpt
```

HOAM 的 `knn.index`、`dataset.pkl`、`mean_std.json`、`config_used.yaml` 預設
從 `--hoam-model-path` 所在目錄尋找（也就是 `hoam build-knn` 的輸出位置），
需要時再用 `--hoam-index` 等參數個別指定。

### 光源篩選

檔名規則與 `group_images.py` 相同：

```
{Component Name}_{Pad ID}_{光源}.jpg
```

預設 `--light all` 不看光源，資料夾裡的每張影像都推論；要只推論單一光源時：

```bash
uv run scripts/e2e_infer.py -i ./IMAGES -o ./RESULTS --light SolderLight \
    --yolo-model ./models/yolo/best.pt --ok-label component_ok --ok-count 1 \
    --anomaly-model dinomaly --anomaly-model-dir ./models/dinomaly
```

光源比對忽略大小寫且由右往左找，所以 `crop_images.py` 加上的 `_1`、`_2` 後綴
（`C1_1_SolderLight_1.jpg`）仍能正確解析。指定光源時，檔名解析不出光源的影像會
記 warning 並跳過，統計分別計入 `other_light`（光源不符）與 `light_unparsed`
（檔名不符規則）；`--light all` 則不解析檔名，兩個計數都會是 0。

只跑光源篩選、方向校正與 YOLO，確認流程與判定，不寫入影像：

```bash
uv run scripts/e2e_infer.py -i ./IMAGES -o ./RESULTS \
    --yolo-model ./models/yolo/best.pt --ok-label component_ok --ok-count 1 \
    --anomaly-model dinomaly --anomaly-model-dir ./models/dinomaly --dry-run
```

### 主要參數

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `-i`, `--input` | （必填） | 單一影像或要遞迴搜尋的目錄 |
| `-o`, `--output-dir` | （必填） | 輸出根目錄 |
| `--work-dir` | `<output-dir>/_work` | 旋轉後影像與 anomalib 輸入的暫存目錄 |
| `--limit` | 無 | 只處理前 N 張（在光源篩選之後），適合先跑小批驗證 |
| `-l`, `--light` | `all` | 只推論指定光源：`SolderLight` / `UniformLight` / `all`，忽略大小寫 |
| `--target-orientation` | `landscape` | 所有非正方形影像要轉成的方向 |
| `--yolo-model` | （必填） | YOLO `.pt` 模型路徑或名稱 |
| `--ok-label` / `--ok-count` | （必填） | 與 `yolo_classify.py` 完全相同的規則 |
| `--ok-overlap-iou` | `0.80` | 與 `yolo_classify.py` 相同的重複 OK 框判定；`0` 關閉 |
| `--center-tolerance` | `0.25` | 至少一個去重後的 OK bbox 中心須符合此水平、垂直容許比例 |
| `--ok-angle-target` / `--ok-angle-tolerance` | `0` / 關閉 | OBB OK 框的目標長軸角度與允許偏差，單位 degree |
| `--ok-max-center-distance` | 關閉 | OBB OK 框中心到影像中心的最大距離，單位 px。只用上限內的 OK 框比對缺陷 |
| `--ok-min-edge-distance` | 關閉 | 兩個 OBB OK 框間距的下限，單位 px |
| `--save-ok-annotated` | 關閉 | 另外把 YOLO 判 OK 的複判素材寫到 `OK/` |
| `--anomaly-model` | （必填） | `dinomaly` / `anomaly_dino` / `patchcore`，接受 `anomalydino`、`patch-core` 等別名 |
| `--anomaly-model-dir` | （必填） | 模型根目錄；有類別路由時每個類別一個子資料夾 |
| `--anomaly-ckpt` | 無 | 指定單一 checkpoint，等於跳過類別路由 |
| `--anomaly-image-size` | 無 | `448` 或 `448x448`；未指定時 batch size 會被降為 1，避免不同尺寸無法合批 |
| `--anomaly-threshold` | 無 | 改用分數比較，取代 checkpoint 自帶的 OK/NG 判定 |
| `--no-result-image` | 關閉 | 不輸出 `*_result.png` |
| `--hoam-root` | 無 | HOAM repo 路徑（或其 `src`），未安裝 hoam 套件時必填 |
| `--hoam-model-path` | 見說明 | HOAMV2 `.pt`；`anomaly_dino` / `patchcore` 且未給 `--anomaly-ckpt` 時必填 |
| `--hoam-k` | `1` | KNN 取幾個鄰居，類別採多數決，同票時取最近的 |
| `--accelerator` / `--devices` | `auto` | Lightning 的 accelerator 與 device 設定 |
| `--on-exists` | `suffix` | 已存在時：`suffix` / `skip` / `overwrite` |
| `--dry-run` | 關閉 | 只跑方向校正與 YOLO 判定，不寫影像、不做異常推論 |

單張影像失敗只會記在該列的 `error` 欄位，不會中斷整批；最後只要有任何錯誤離開碼
為 `1`，參數或模型設定不合法為 `2`，全部成功為 `0`。

### macOS 注意事項

faiss 與 torch 各自帶了一份 OpenMP runtime，在 macOS 上執行 HOAM 路由時可能出現
`OMP: Error #15`。加上環境變數即可繼續執行：

```bash
KMP_DUPLICATE_LIB_OK=TRUE uv run scripts/e2e_infer.py ...
```

## 開發

程式碼遵循 [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)：
80 字元行寬、型別註記、以及 `Args:` / `Returns:` 區段的 docstring。

## Chip R/C 爐後焊點複判

獨立入口 `python -m apl_solder.cli` 共用 yolo_classify 的 Detection、長軸、去重與分類規則。既有 CLI 不會自動啟用。從專案根目錄執行，使用 `uv sync` 安裝基本套件。若要匯出並驗證 ONNX，請改用 `uv sync --extra onnx`。首次使用預訓練權重需可下載或已有 timm 快取。設定在 configs/solder_siamese.yaml，預設 128×128 RGB 等比例補邊。每次指定新的輸出目錄。

### 從 ChipRC OK / NG 資料夾建立訓練集

每張影像需有一顆元件且兩端焊點完整可見。OK 目錄應只包含已確認雙側焊點正常的影像。兩個目錄會遞迴掃描，請分開存放，輸出請指定空目錄。原圖會保留。

```bash
uv run python scripts/prepare_chiprc_dataset.py \
  --model models/best-obb.pt --body-label good \
  --ok data/ChipRC/raw/OK --ng data/ChipRC/raw/NG \
  --out data/ChipRC/prepared

uv run python scripts/label_chiprc.py --source data/ChipRC/prepared
```

- `--body-label` 對應 OBB 模型中的元件本體類別，預設使用 YAML 的 `ok_label`。若好壞元件都有本體框，可重複指定，例如 `--body-label good --body-label bad`。請勿選用只框焊點或缺陷的類別。可加 `--device mps`、`--device cpu` 或 `--device 0`。
- 若影像像是 `OK/B001/R1.jpg` 和 `NG/B001/R2.jpg`，請在裁切指令加上 `--board-regex '^([^/]+)/'`，以相對路徑第一層作為板號。若為 `B001_R1.jpg`，可用 `--board-regex '^([^_]+)_'`。每張都要能擷取板號。未指定時用 sample_id 逐圖分組，同板可能跨訓練與測試集。
- `preview/` 顯示原圖與裁切框，`left/`、`right/` 存放對齊後的焊點。請先抽查裁切結果。讀圖失敗、去重後本體框數量不為一或裁切失敗的樣本列在 `review.csv`，不進入 GUI。
- GUI 需要支援 Tkinter 的 Python。只審核 NG 來源，按預覽青框為左、橘框為右。按 `1` 左 NG、`2` 右 NG、`3` 雙 NG、`4` 雙 OK、`5` 排除、`0` 取消標註。左右方向鍵可回看與更正，`s` 跳到下一張待標。無法可靠判斷兩端品質時可排除。
- 每次操作後自動儲存。重新開啟同一目錄會從第一張待標開始。請保留 `annotations.csv`，它記錄所有成功裁切的樣本與進度。GUI 會依此重建 `manifest.csv`，其中只含預設雙側正常的 OK 及已標註的 NG 來源樣本。不要同時開兩個視窗編輯同一目錄。

確認待標數為零並檢查 review.csv 後，可用下列指令訓練。驗證集需涵蓋正常、異常焊點與品質相同、相異的配對。

```bash
uv run python -m apl_solder.cli train --source data/ChipRC/prepared/manifest.csv --out results/chiprc_v1
```

### 少量 ChipRC 資料的離線擴增

從已標註的原始 manifest.csv 開始，至少需要三個獨立群組。先確認 board_id 對應實際板號。若沿用逐圖分組，同板不同元件仍可能跨集合。以下指令適用於 PowerShell。

```powershell
uv run python scripts/augment_chiprc_dataset.py --source data/ChipRC/prepared/manifest.csv --out data/ChipRC/aug_v1 --ok-copies 1 --ng-copies 3
uv run python -m apl_solder.cli train --source data/ChipRC/aug_v1/manifest.csv --config data/ChipRC/aug_v1/train.yaml --out results/chiprc_aug_v1
uv run python -m apl_solder.cli evaluate --source data/ChipRC/aug_v1/manifest.csv --checkpoint results/chiprc_aug_v1/best.pt --out results/chiprc_eval_v1
```

工具先切分，再將所有原始 ROI 另存為 PNG，僅在訓練集新增變體。預設每對 00 多一份，每對 01、10、11 多三份。左右同步調整亮度、對比、gamma 和上下翻轉，分別加入輕微雜訊。輸出的 manifest.csv 以 dataset_split 固定集合，augmented_from 記錄原始 sample_id。每次重新擴增請使用原始清單和新的輸出目錄。

請搭配輸出的 train.yaml 訓練，保留線上左右交換並關閉重複的影像效果。原設定若為自動校準且驗證集缺配對類別，工具會警告並在輸出設定使用固定門檻 [0.5, 0.5, 0.5]，僅供實驗。擴增無法產生缺少的缺陷類別或獨立板號。

### 準備資料

原圖 CSV 範例（corners 是按周界排列的元件本體 OBB 絕對像素座標，影像相對 CSV 所在目錄）。每列一顆，標籤 0 為 OK，1 為 NG。

```csv
sample_id,image_path,corners,left_label,right_label,component_label,package_type,part_number,board_id,batch_id
b1_R1,images/R1.jpg,"[[60,80],[140,80],[140,120],[60,120]]",0,1,1,0603,R10K,b1,lot1
```

預設 `roi.mode: voc_square` 直接使用 scripts/crop_voc_sides.py 的 crop_side，以 OBB 兩端中點為中心、短邊為正方形邊長，雙三次插值校正角度。右圖裁後再水平翻轉，越界則送 REVIEW。含 outside 且未指定 mode 的舊設定與 checkpoint 沿用比例裁切。切換新方式時請重新 prepare、訓練模型並重新校準 SSIM／HOG 門檻。直接讀取已裁切的 manifest 不會重新裁圖。

左右依影像長軸角 [-90°,90°) 定義，負軸青框為左、正軸橘框為右。垂直附近可能換端，請用預覽確認。裁切已將兩側統一為外側朝左。可先空着兩側標籤產生 ROI，訓練前須補齊。也可直接提供 manifest.csv，把 image_path 和 corners 換成 left_image_path、right_image_path，右圖須已對齊。component_label 僅表示焊點 NG，留空時按 OR 推導。pair_label 以 XOR 計算。

```bash
python -m apl_solder.cli prepare --source raw.csv --out prepared
python -m apl_solder.cli train --source prepared/manifest.csv --out run1
python -m apl_solder.cli evaluate --source prepared/manifest.csv --checkpoint run1/best.pt --out evaluation
python -m apl_solder.cli infer --source images --yolo best-obb.pt --ok-label good --checkpoint run1/best.pt --out predictions
python -m apl_solder.cli export --checkpoint run1/best.pt --out deploy --device cpu
```

prepare 的 review.csv 收錄越界、尺寸不足或長軸不明的樣本。請依預覽調整 roi，再重新準備資料。train 和 prepare 可加 --config 指定同一 YAML。group 可選 board_id、batch_id 或 part_number，使用固定 seed 依群組切分約 70/15/15，請檢查 split.csv 各組缺陷覆蓋率。自動校準需驗證集同時有正常和異常焊點，以及品質相同和相異的配對。只有示例一列無法訓練。

訓練前會列出各集合的 pair_label 數量。左右標籤 00、11 屬於 0，01、10 屬於 1。自動校準時，若驗證集缺其中一類，程式固定測試集並依原群組規則最多再嘗試 99 次切分，尋找訓練集和驗證集均包含兩類的組合。若仍無法校準，程式會在建立模型前停止，請檢查輸出目錄的 split.csv。必要時補充不同板號的單側 NG 樣本。固定門檻可略過校準，但無法補足缺少的訓練樣本。

訓練採 AdamW、cosine scheduler、CUDA AMP、驗證 loss 早停。pos_weight 依左、右、配對排列。可設定 freeze_epochs。中斷後以相同設定及 manifest 加 --resume run1/last.pt 並改用新輸出目錄。history.csv 與 training_curve.png 記錄訓練過程。best.pt 依最低驗證 loss 保存。thresholds 留空時用驗證集 F2 最大值選共用單側門檻及獨立配對門檻，可指定 [left,right,pair] 覆寫。F2 僅供實驗，須依產線漏檢與過檢要求驗收。

evaluate 使用同一份 manifest 的保留測試集，輸出 metrics.json、predictions.csv、混淆矩陣和 ROC/PR 圖。component_binary 只評估兩側任一超標，曲線以最大單側分數減其門檻計算。00/01/10/11 分列最終三種狀態。released_ng_rate 僅計入實際放行的 NG。此評估不含 YOLO 前段，也不含被 prepare 排除的樣本。

infer 適用每圖一顆目標。請將範例中的 `good` 換成 YOLO 正常元件本體的類別名稱，大小寫須一致。`--ok-label` 僅覆寫當次推論，省略時讀取 checkpoint 的 `ok_label`。名稱不符時會列出可用類別，無須重新訓練。

YOLO 判 NG 即保留，無偵測或無效 ROI 送 REVIEW。任一側超標判 NG，只有配對超標送 REVIEW。輸出分類原圖、ROI 預覽及 JSON/CSV。elapsed_ms 含讀圖、推論與預覽，未含分類複製。品質相同不保證雙側皆正常。

export 產生 solder.onnx 和 settings.json，CPU Runtime 比對 batch 1、3。TensorRT 部署時為 left_roi 和 right_roi 設相同 batch 範圍，使用與 data.tensor 一致的 NCHW FP32 前處理，對三個 logits 執行 sigmoid，再套 checkpoint 門檻。請另以真實影像確認 FP16 誤差及延遲。

### scripts/solder_symmetry.py — ROI Crop + SSIM + HOG

沿用上方 e2e 環境和 ROI 設定，不需 Siamese checkpoint。以下三種輸入擇一，輸出目錄須為空。

```bash
python scripts/solder_symmetry.py -s images -m best-obb.pt --ok-label good -o symmetry_images
python scripts/solder_symmetry.py -s raw.csv -o symmetry_raw
python scripts/solder_symmetry.py -s prepared/manifest.csv -o symmetry_pairs
```

影像模式支援單檔或遞迴目錄，預期每張一顆本體。CSV 欄位同上，路徑相對 CSV，已裁好的左右圖須同尺寸且右圖已鏡像。CSV 模式不跑 YOLO。可用 --config 指定其他 ROI 設定。

scores.csv 保留來源欄位與 folder 索引。各編號目錄有 left.png、right.png、heatmap.png，從 OBB 裁切時另有 preview.png。熱圖由截斷至 [0,1] 的 1−SSIM 產生，暖色代表局部差異較大。summary.json 記錄設定與計數。

以灰階 96×64 計算 SSIM 與 HOG 餘弦相似度，綜合分數為 w × clip(SSIM,0,1) + (1−w) × HOG，--ssim-weight 預設 0.4。未指定 --threshold 時只量測（SCORED）。指定後低於門檻為 REVIEW，其餘為 PASS。無法定位、裁切越界或梯度不足送 REVIEW，YOLO 已判 NG 則 result 保留 NG。PASS 僅代表通過對稱檢查，兩側同時缺錫仍可能高度相似。請以真實驗證集分封裝和光源校準門檻。
