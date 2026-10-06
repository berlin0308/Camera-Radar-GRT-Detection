# Implementation Plan — after Table 0 (Fall 26 Capstone)

> Status: In progress (grilled 9/24) · Last updated: 2026-09-27

## Problem
Table 0 已完成（9/24）：GRT `base` / `occ2d` 在 3 條 outdoor 測試軌跡上完全重現作者的 eval，R 的 clean BEV baseline = 1.076 m mean / 0.779 m median。
但 Tables 1–4 需要的東西幾乎都還沒有：沒有 C 和 L 的 BEV、沒有 augmented split、沒有 fusion head、沒有訓練資料，也還沒定「共同 FOV」。
剩下 ~10 週、Po-Lin 每週 3–6 小時，而且 11/30–12/7 不能再跑新實驗。這份計劃把 `docs/plan.md` 的 Step 5–12 拆成可以照順序執行的工作，並標出每個需要 Po-Lin 決定或批准的點。

## Goals
1. **10/26：** augmented test split 完成（camera night/rain/snow、LiDAR rain/snow/sector occlusion/full dropout、radar rain/snow），一個指令可重現；Cosmos go/no-go 有結論。
2. **11/9：** Table 1 / Table 3 的單一感測器欄位（C、R、L）全部有數字，同一套 eval code、同一個 FOV crop。
3. **11/23：** fusion head 訓練完成，Tables 1–3 填滿；Table 4 有至少一次真實夜間拍攝的數字（或觸發 stop rule 改成 lab demo）。
4. **12/7：** poster / video / website 用的 Figure B 和表格都能從 repo 一鍵產生。

## Non-goals
- **不用 GRT 訓練軌跡訓練 fusion**：它們對 GRT 是 in-sample，會讓 fusion 過度信任 R（grill 9/24）。9/26 Po-Lin 決定仍把整個 I/Q-1M 下載下來（含 indoor），留作相機標定、Cosmos 試跑，或 fusion 資料不夠時用 train 軌跡最後 20% 的 GRT validation 段（要另外決定）。
- 不做 indoor。bike 只用它的 4 條 test 軌跡。
- 不 fine-tune GRT、不訓練 depth model（Depth Pro 直接 zero-shot 用，只加地面尺度校正）。
- 不改 GRT 的 Chamfer 定義、不升級 nrdk submodule（9/24 已決定）。
- 不做 Cartesian BEV 版本（9/24 決定只用 GRT 原生 polar 網格）。
- 不寫任何 CP（15-663）專案的 code，包括 classical radar FFT → 3D chain。
- plan.md 已列的 non-goals 全部照舊（3D detection、fusion 架構創新、sensitivity curve…）。

## Users / Scenarios
- **Po-Lin：** 每兩週的會議前需要一張「目前數字」的表；只在決策點花時間（radar degradation 參數、Cosmos go/no-go、stop rule、下載/GPU 批准）。
- **Matt（9/28、10/12…）：** 想看到 GRT 在 fusion 裡真的有用，且 radar 的天氣模型有物理依據。
- **Poster 讀者：** 從 Table 2（Δ%）和 Figure B 一眼看出「相機晚上壞掉、radar 不壞、C+R 撐住」。

## Scope
**In scope:**
- 共同 FOV 定義 + R baseline 重算
- C baseline：fisheye undistort → Depth Pro（給真實焦距）→ 地面尺度校正 → 3D 點 → polar BEV
- L：single-frame LiDAR → polar BEV（用 nrdk `lidar2d` 同一套轉換，clean L = GT）
- Augmentation：camera（physics 保底 + Cosmos 限時試）、LiDAR（rain/snow scattering、sector occlusion、full dropout）、radar（rain/snow，參數等 Matt）
- Fusion head：polar BEV 上的小 2D CNN，modality dropout，一個 model 同時產出 C+R 和 C+L+R
- `eval/`：統一的 Chamfer eval（mean + median）、`make_tables.py` 產生 Tables 0–4、Figure B
- 真實拍攝的 inference pipeline（red-rover 資料是同一個 roverd 格式）

**Out of scope:** GRT 訓練軌跡、indoor、GRT fine-tune、feature-level fusion（stretch only）、public dataset sanity check（有空才做）。

## Approach

### A. 一個網格、一把尺
- 所有 modality 都輸出 GRT 原生 polar BEV：256 range bins（8.74 cm，0–22.4 m）× 1024 azimuth（±90°），height band 和 nrdk `lidar2d` 一樣（z −0.3 到 0.6 m）。
- GT = nrdk `lidar2d` transform 產生的 `occ2d`（clean LiDAR）。
- Chamfer = nrdk `PolarChamfer2D`（pinned @682b4fb），再加一個 **FOV mask**：只保留相機看得到的 azimuth 範圍。所有 C / R / L / fusion 在同一個 mask 下算，報 mean + median（m）。
- FOV 取 camera ∩ radar 水平視角。相機是 fisheye，實際角度要從 I/Q-1M 的 camera metadata / calibration 讀出來 `[需先試]`。

### B. 單一感測器 baselines
- **R：** 直接用 `occ2d` checkpoint 的 logits（eval 時存下 `bev` 輸出），套 FOV mask 重算 → Table 1 R clean。
- **L：** 對（可能被 augment 過的）LiDAR 跑同一個 `lidar2d` transform。clean / night 時 L = GT → Chamfer ≈ 0，只當 reference（oracle rule）。
- **C：** 每個 radar frame 取時間最近的相機 frame → undistort 成 113° pinhole → **Depth Pro**（給真實焦距）→ **地面尺度校正** → 反投影成 3D 點 → 用 extrinsics 轉到 LiDAR 座標 → 同一個 height band → polar binning。
  - 9/27 改（原本是 Depth Anything V2）：在 fifth 1 分鐘上，單眼 metric depth 的尺度整個錯（DA V2 高估約 5 倍、Depth Pro 低估約 4 倍，C = 8.0 m）。每幀用畫面下方的路面把「相機離地高度」縮放成 H 之後，Depth Pro 降到約 1.0 m、DA V2 約 1.35 m。見 `docs/experiments.md` 9/27。
  - **H 是每個平台一個常數，不是每幀用 LiDAR。** 9/27 用 LiDAR 量了 42 條軌跡的離地高度：手持 0.93–1.17 m（各軌跡中位數），腳踏車 1.07–1.16 m。規則：H 取該平台**訓練軌跡**的中位數（手持約 1.00 m、腳踏車約 1.12 m），不碰測試軌跡；我們自己拍的資料用捲尺量 rig 高度（或用 rig 的 LiDAR 同樣方法量）。相機相對 LiDAR 的高度差（extrinsics 的 t_z）9/28 一起問。
  - 手持時 rig 會傾斜：地面要擬合平面（含法向量），不能假設相機正對水平；看不到地面的幀（前面有車、人）沿用前幾幀的尺度。
  - `[需先試]` I/Q-1M 是否有 camera intrinsics + camera↔radar extrinsics（plan 的 A9）。沒有的話要自己標定或用 LiDAR↔camera 對齊估，這是整份計劃最大的未知。
  - `[已試 9/27]` 單眼 metric scale 不可信 → 改地面尺度校正（上面）。

### C. Augmented split（7 條 held-out 軌跡：outdoor 3 + bike 4）
- **Camera（physics 保底）：** night = 降曝光 + gamma + Poisson/read noise + 模糊；rain/snow = Koschmieder attenuation + airlight（用 C 的 depth 當距離）+ 雨絲/雪點 overlay。參數寫進 `configs/aug/*.yaml` 和 `docs/experiments.md`。
- **Camera（Cosmos 限時試，≤ 1 週）：** 用 Spring 的 `run_env_inference_from_manifest.py`（depth + edge ControlNet），拿 1 段 I/Q-1M 影片試 night/rain。10/26 看三件事：VRAM / 速度、魚眼畫面品質、幾何有沒有被改動（改了 depth 就不能當同一個 GT）。不過關就只用 physics。
- **LiDAR：** 扇區遮擋（一個方位角扇區完全沒有回波，30° / 60°，模擬泥巴或灰塵蓋住感測器；9/24 取代 beam dropout，因為 beam dropout ×4 下 L 仍只有 0.12 m）、full dropout（空輸入）；rain/snow 用 Hahner et al. 的 fog / snowfall simulation 的方法。`[風險]` 那些方法需要 intensity，我們下載時排除了 `lidar/rfl`，需要補下載 rfl（每條約 1.7 GB）。
- **Radar：** night = no-op（by construction，表格標註）。rain/snow 在 raw IQ 或 range-Doppler 上加 two-way attenuation（例如 ITU-R P.838 的 77 GHz specific attenuation）+ 雨滴 backscatter clutter / noise floor 提升。方法和參數等 9/28 Matt 建議後定，所有數值和出處寫進 `docs/experiments.md`。

### D. Fusion head
- 輸入 channels：R logit（或 sigmoid prob）、C occupancy、L occupancy，加上每個 modality 的 present-mask channel。
- 模型：小的 2D U-Net（~1–3 M params），polar 網格上跑；azimuth 方向 circular padding 不需要（±90° 不閉合）。
- Loss：和 nrdk `Occupancy2D` 一樣的 range-weighted BCE + Dice（0.9 / 0.1）。
- Modality dropout：訓練時 L 以 p≈0.5 丟掉或換成 augmented 版本、C 以 p≈0.3 丟掉；資料混 clean + night/rain/snow + LiDAR failure。
- Eval：同一個 model，mask 掉 L = C+R；全開 = C+L+R。
- 資料：只用 GRT **沒看過**的 7 條 test 軌跡（outdoor 3 條 + bike 4 條，約 24 萬 frames），**按地點做 5-fold**：fifth / shadyside.central / shadyside.west / edgewood（.back + .out）/ ptbreeze（.back + .out）。同一地點的來回兩趟一定放在同一個 fold。每個 fold 用其他 4 個地點訓練、在留下的地點測試；表格數字 = 各 fold 的測試結果合併。outdoor 和 bike 分開報。
- R logits 和 C BEV **先預算好存檔**（每 4 frame 取 1 frame 用於訓練），訓練時只讀 polar tensor，所以訓練本身很便宜；5 個 fold 各訓練一次。
- 已實測（9/25 pilot）：20k 步每個 fold 92 分鐘；validation 在約 8k 步就停止下降，預設改成 8k 步（每個 fold 約 0.9 GPU-hour，5 folds 約 4.5 GPU-hour）。
- **感測器健康檢查（9/25 決定）：** LiDAR 某一幀完全沒有回波，就把 L 標成不在。沒有這條規則時，全掉光的 L 讓 fusion 比 R 差 24%。

### E. Tables 與圖
- `eval/make_tables.py` 讀 `data/results/**/metrics.npz`，輸出 Tables 0–4 的 markdown（貼進 poster / Notion）和 Table 2 的 Δ%。
- Figure B：camera | C BEV | R BEV | C+R BEV | LiDAR GT，day / night，用 `nrdk/vis/voxels.py` 的 polar → BEV 繪圖。

### F. Real-world
- Po-Lin 負責 rig bring-up（CP 時數）。只要錄出 roverd 格式（radar IQ + LiDAR + camera），就走和 I/Q-1M 完全一樣的 C / R / C+R inference。
- 11/9 stop rule：錄不到 raw ADC → lab demo，Table 4 改成定性圖。

### 算力 / 下載預估（超過門檻的都要 Po-Lin 先批准）
| 項目 | 預估 | 需要批准？ |
|---|---|---|
| bike 4 條 test 軌跡（含相機） | 151 GiB，下載約半天 | ✅ 9/24 grill 時同意；開始前再確認 |
| 7 條 test 軌跡補 `lidar/rfl` | ~12 GB | 否 |
| GRT `base`/`occ2d` 在 bike test 上的 eval（驗證對上作者） | ~1.5 GPU-hour | ✅ |
| R 重算（FOV mask，只重算 metric，不重跑 GRT） | 分鐘級 | 否 |
| C baseline 7 條軌跡（Depth Pro，~24 萬 frames；速度 9/27 待量） | 約 4–8 GPU-hour（待量） | ✅ |
| C 在 night/rain/snow × 7 條軌跡 | ~12–15 GPU-hour | ✅ |
| R 在 rain/snow × 7 條軌跡 | ~2–3 GPU-hour | ✅ |
| Fusion head 訓練（5 folds × 每次） | 每 fold 約 0.9 GPU-hour（8k 步，含測試）；5 folds 約 4.5 GPU-hour | ✅ |
| Cosmos 試跑 1 段影片 | 未知，先量 | ✅ |

## Assumptions
- 相機 calibration 可以在 10/5 前拿到：向 Matt / Tianshu 要，或用 `lidar/rfl` 自我標定約 1 週（I/Q-1M 本身沒有，9/24 已確認）。時間同步已確認可用（~14 ms）。
- 地面尺度校正後，C 的 Chamfer 在 clean 時比 R 差但同一個量級（fifth 1 分鐘：C 約 1.0 m vs R 0.34 m，9/27）。每個平台一個 H 常數夠用：H 差 20% 時 Chamfer 只變約 0.1–0.25 m（9/27 敏感度測試）。
- 每個 fold 約 19 萬 frames（每 4 frame 取 1 約 5 萬）足夠訓練一個小 fusion head。
- bike 軌跡的相機 calibration / FOV 和 outdoor 一樣（同一台 rig，只是裝在腳踏車上），待驗證。
- 相機的水平 FOV（依規格推算約 83–85°）遠小於 radar 的 ±90°，所以 FOV mask 會讓 R baseline 數字明顯改變。
- 下載速度維持 4–10 MiB/s。
- Matt 在 9/28 會給 radar 天氣模型的方向。

## Risks & open questions
- `[風險→已確認 9/24]` **I/Q-1M 沒有公開相機 calibration**（資料、nrdk/roverd code、red-rover 文件都查過，見 `docs/calibration.md`）。緩解：9/28 先問 Matt / Tianshu；沒有就用 `lidar/rfl` 反射率影像對相機做自我標定（約 1 週）。依規格推算相機水平 FOV 約 83–85°，只涵蓋 radar ±90° 的一半不到。
- `[風險→已確認 9/27]` **單眼 metric depth 的尺度在低位置 + 113° 魚眼上完全不對。** 緩解（已採用）：地面尺度校正，H 每個平台一個常數、取自訓練軌跡。不用 LiDAR 對每條測試軌跡做 median scaling（那會讓 C 看起來比實際好）。
- `[風險]` **H 在平台之間、同一條軌跡內都會變。** 手持：不同軌跡 0.93–1.17 m，軌跡內 p10–p90 約 ±15%；腳踏車較穩（±10%）。三條 outdoor 測試軌跡是 1.09–1.17 m，比手持訓練中位數 1.00 m 高 9–17%，C 會系統性偏近。緩解：報這個偏差；如果影響大，改成每條軌跡從前 N 秒的畫面自己估（不需要 LiDAR 的方法）再決定。我們自己拍時一定量 rig 高度。
- `[風險]` **LiDAR weather sim 需要 intensity。** 緩解：`lidar/rfl` 已於 9/24 補下載完成（7 條軌跡）；如果方法不相容於 Ouster range image，退回簡化版（距離相關 dropout + 近距離 clutter 點），並記錄參數。
- `[風險]` **Fusion 學會抄 LiDAR / 被夜間相機拖垮。** 緩解：modality dropout + 訓練資料含 night；每次訓練後先看兩個 sanity check：LiDAR-dropout 列 C+L+R ≈ C+R、night 列 C+R ≤ R。
- `[風險]` **BEV Chamfer 長尾（empty map = 64 bins）主導平均值。** 緩解：所有表格同時報 mean / median；在 poster 說明。
- `[風險]` **Cosmos 改動場景幾何。** 改了就不能和 clean GT 配對 → 直接 no-go。
- `[待決]` Radar rain/snow degradation 的方法與參數 — 9/28 問 Matt，10/12 前定案。
- `[待決]` FOV mask 的確切 azimuth 範圍 — 讀完 camera calibration 後定（預計 10/5 前）。
- `[風險]` **Poster headline 等結果出來才決定（Po-Lin 9/24 選擇）。** 有被質疑「看了數字才挑說法」的風險。緩解：所有 Table 1–4 都完整報出，不挑列；headline 在 poster 上附上它來自哪張表。
- `[風險]` **fusion 只有 5 個地點可以輪流訓練**，每個 fold 的訓練場景多樣性有限；fold 之間數字的變異要一起報。
- `[待決]` Cosmos go/no-go — 10/26。
- `[待決]` 真實拍攝 stop rule — 11/9。

## Acceptance criteria
- [ ] `eval/chamfer_eval.py` 對 R 的結果，在不加 FOV mask 時和 Table 0（1.076 m）一致。
- [ ] FOV mask 定義寫在 `configs/`，C / R / L / fusion 共用同一份。
- [ ] Clean L 的 Chamfer ≈ 0（證明 L 和 GT 用同一個轉換）。
- [ ] C baseline 在 3 條測試軌跡上有 mean / median，並附 Figure B 的 day 範例。
- [ ] `augment/` 每種條件有一個指令可以重現，參數和出處在 `docs/experiments.md`；radar night 標註 = clean by construction。
- [ ] GRT 在 bike 4 條 test 軌跡上的 `base` / `occ2d` eval 對上作者的檔案（和 outdoor 一樣的標準）。
- [ ] Fusion 的 5 個 fold 都沒有同一地點同時出現在訓練和測試。
- [ ] Fusion head：clean 列 C+R 不比 R 差（9/24 降級後的主張；贏過 R 是加分）；night 列 C+R ≤ R；LiDAR-dropout 列 |C+L+R − C+R| 小於 5%。
- [ ] Rain / snow 列在所有表格和 poster 上標明「模擬」，radar 參數附出處；Table 4 rain 列維持 bonus。
- [ ] `eval/make_tables.py` 一個指令產生 Tables 0–4 + Δ%。
- [ ] 每個實驗都有 `docs/experiments.md` 條目 + Notion Experiments Log 一列（含 commit）。

---

## Implementation plan

這是照順序的執行清單。標「Claude Code」的由 Claude Code 在伺服器上做（長工作一律 tmux 背景跑），標「Po-Lin」的是只有你能做的決定或實體工作。

### 1. Steps
| # | 要做什麼 | 產出 | 誰 | 大概時間 |
|---|---------|------|----|---------|
| 1 | ✅ 9/24 查完：沒有公開 calibration；時間同步 OK（~14 ms）；HFOV 估計 83–85°；LiDAR 全景圖和相機左右方向相反，要先確認 | `docs/calibration.md` | Claude Code | 9/24 |
| 1b | 若 9/28 拿不到 calibration：用 `lidar/rfl` ↔ 相機自我標定 → `configs/calibration/red_rover.yaml` + `configs/fov.yaml` | calibration 檔 | Claude Code | 9/28–10/5 |
| 2 | 背景下載 bike 4 條 test 軌跡（151 GiB）+ 7 條軌跡的 `lidar/rfl`；在 bike 上跑 GRT eval 驗證對上作者 | bike 資料 + 驗證 | Claude Code | 9/25–9/29 |
| 3 | Kick-off：scope、radar 天氣模型、Chamfer 定義差異、借 rig | 會議紀錄（Notion） | Po-Lin | 9/28 |
| 4 | 把「C+R 不比 R 差」和「rain/snow 標明模擬」的主張調整告訴 Matt | 會議紀錄 | Po-Lin | 9/28 |
| 5 | `eval/chamfer_eval.py`（nrdk PolarChamfer2D + FOV mask，mean/median）+ 驗證等於 Table 0 | eval 模組 | Claude Code | 9/28–10/2 |
| 6 | `bev/lidar_to_bev.py`（重用 nrdk lidar2d）+ clean L ≈ 0 sanity check；R 套 FOV 重算 | L / R clean 數字 | Claude Code | 10/1–10/5 |
| 7 | ✅ 9/27 pilot：`bev/camera_depth.py` + `bev/camera_to_bev.py`；DA V2 尺度錯 → 改 Depth Pro + 地面尺度校正（H 每個平台一個常數，取自訓練軌跡）。接著：地面平面擬合、跑完 fifth | C 在 fifth 的數字 + 圖 | Claude Code | 9/27–10/9 |
| 8 | C baseline 跑完 3 條測試軌跡 → Table 1 C/R clean | **10/12 會議數字** | Claude Code（GPU 批准） | 10/9–10/12 |
| 9 | Radar degradation 方法定案 | 參數 + 出處 | Po-Lin（依 Matt 建議） | 10/12 前 |
| 10 | `augment/camera_physics.py`、`augment/lidar_corrupt.py`、`augment/lidar_weather.py`、`augment/radar_degrade.py` | augmented test split | Claude Code | 10/5–10/23 |
| 11 | Cosmos 限時試（1 段影片） | go/no-go 證據（圖 + VRAM/速度） | Claude Code（GPU 批准） | 10/12–10/19 |
| 12 | 在 augmented split 上跑 C / R / L → Table 1/3 單一感測器欄位 | 單一感測器數字 | Claude Code | 10/19–11/2 |
| 13 | **10/26 會議：Cosmos go/no-go** | 決定 | Po-Lin | 10/26 |
| 14 | 預算 7 條軌跡的 R logits + C BEV（含 augmented）；定義 5 個地點 fold（`configs/fusion/folds.yaml`） | 訓練用 tensor 快取 | Claude Code（GPU 批准） | 10/26–11/2 |
| 15 | `fusion/model.py` + `fusion/train.py`（modality dropout、按地點 5-fold）；第一次訓練 + 兩個 sanity check | 第一版 C+R / C+L+R | Claude Code | 11/2–11/12 |
| 16 | Rig bring-up；**11/9 stop rule** | 能錄 roverd 格式 or lab demo | Po-Lin | 10/19–11/9 |
| 17 | Fusion 調整 1–2 輪 + `eval/make_tables.py` → Tables 1–3 | 表格 | Claude Code | 11/12–11/23 |
| 18 | 真實拍攝（同路線 day + night）+ `realworld/infer_capture.py` → Table 4 | Table 4 + 比較影片 | Po-Lin 拍，Claude Code 跑 | 11/9–11/23 |
| 19 | Figure B + poster 用的圖表 | 圖檔 | Claude Code | 11/23–11/29 |
| 20 | Poster / video / website（不再跑新實驗） | 最終交付 | Po-Lin | 11/30–12/7 |

### 2. Notion structure
Notion 的 capstone 結構已經建好，不需要新增頁面，只需要照節奏更新：
- `16-622 MSCV Capstone`
  - `└─ Meeting Notes (Fall)` — 每次會議一頁；9/28 Kick-off 議程加上：Chamfer 定義差異、radar 天氣模型、Cosmos 限時試的計劃
  - `└─ Experiments Log` — 每個實驗一列（Step 6、8、12、15、17、18 都會新增）
  - `└─ Real-world Captures` — 每次拍攝一列（Step 18）
  - `└─ Fall 26 Plan` — 待決事項定案時做 targeted edit
  - `## Milestones` — 10/26、11/9、11/23、12/7 達成時打勾

### 3. File structure
```
MSCV-Capstone/
├── configs/
│   ├── fov.yaml                 # 共同 FOV（azimuth 範圍），所有 eval 共用
│   ├── aug/{night,rain,snow,beam_dropout,lidar_dropout}.yaml
│   └── fusion/{default,folds}.yaml   # folds = 5 個地點
├── bev/
│   ├── grt_to_bev.py            # 存 occ2d logits、套 FOV
│   ├── lidar_to_bev.py          # 重用 nrdk lidar2d transform
│   └── camera_to_bev.py         # undistort → DA-V2 metric → 3D → polar BEV
├── augment/
│   ├── camera_physics.py        # night / rain / snow（保底）
│   ├── camera_cosmos.py         # 限時試；10/26 決定去留
│   ├── lidar_corrupt.py         # sector occlusion, full dropout (beam dropout kept as reference)
│   ├── lidar_weather.py         # rain / snow scattering
│   └── radar_degrade.py         # rain / snow（參數等 Matt）
├── fusion/
│   ├── model.py                 # 小 2D U-Net on polar BEV
│   ├── dataset.py               # 讀預算好的 R/C/L tensor
│   └── train.py                 # modality dropout
├── eval/
│   ├── run_grt_eval.sh          # 已有
│   ├── chamfer_eval.py          # PolarChamfer2D + FOV mask, mean/median
│   ├── make_tables.py           # Tables 0–4 + Δ%
│   └── figure_b.py
├── realworld/
│   ├── capture_notes.md
│   └── infer_capture.py
├── scripts/download_iq1m_bike_test.sh
└── data/  (symlink)
    ├── iq1m/{outdoor/<3 test>, bike/<4 test>}
    ├── cache/{r_logits,c_bev,l_bev}/<condition>/<trace>/
    └── results/<model>/<condition>/<trace>/metrics.npz
```

### 4. Architecture diagram
```mermaid
flowchart LR
  subgraph Data["I/Q-1M held-out: 3 outdoor + 4 bike test traces"]
    CAM["Camera fisheye"]
    LID["LiDAR range image"]
    RAD["Radar raw IQ"]
  end
  CAM --> CAUG["camera_physics.py<br>night / rain / snow"]
  CAM -.-> COS["camera_cosmos.py<br>timeboxed trial"]
  LID --> LAUG["lidar_corrupt + lidar_weather"]
  RAD --> RAUG["radar_degrade.py<br>rain / snow"]
  LID --> GT["nrdk lidar2d<br>clean GT occ2d"]
  CAUG --> CB["camera_to_bev.py<br>undistort, DA-V2, polar"]
  LAUG --> LB["lidar_to_bev.py"]
  RAUG --> RB["grt_to_bev.py<br>occ2d checkpoint"]
  CB --> FUS["fusion head<br>2D U-Net, modality dropout"]
  LB --> FUS
  RB --> FUS
  FUS --> CR["C+R: mask L"]
  FUS --> CLR["C+L+R"]
  CB --> EV["chamfer_eval.py<br>FOV mask, mean + median"]
  RB --> EV
  LB --> EV
  CR --> EV
  CLR --> EV
  GT --> EV
  EV --> TAB["make_tables.py<br>Tables 0-4, Figure B"]
```

```mermaid
gantt
  dateFormat YYYY-MM-DD
  title After Table 0
  section Setup
  Calibration + FOV check        :s1, 2026-09-25, 2026-09-28
  Kick-off                       :milestone, k1, 2026-09-28, 0d
  Download bike test + GRT eval  :s2, 2026-09-25, 2026-09-29
  section Baselines
  chamfer_eval + L + R with FOV  :b1, 2026-09-28, 2026-10-05
  Camera baseline                :b2, 2026-10-01, 2026-10-12
  Meeting: C and R clean         :milestone, m1, 2026-10-12, 0d
  section Augmentation
  Physics camera, LiDAR, radar   :a1, 2026-10-05, 2026-10-23
  Cosmos timeboxed trial         :a2, 2026-10-12, 2026-10-19
  Go/no-go                       :milestone, m2, 2026-10-26, 0d
  Single-sensor on aug split     :a3, 2026-10-19, 2026-11-02
  section Fusion
  Precompute train cache         :f1, 2026-10-26, 2026-11-02
  Fusion v1 + sanity checks      :f2, 2026-11-02, 2026-11-12
  Stop rule                      :milestone, m3, 2026-11-09, 0d
  Tuning + Tables 1-3            :f3, 2026-11-12, 2026-11-23
  section Real-world
  Rig bring-up by Po-Lin         :r1, 2026-10-19, 2026-11-09
  Capture + Table 4              :r2, 2026-11-09, 2026-11-23
  section Deliverables
  Figure B + charts              :d1, 2026-11-23, 2026-11-29
  Poster, video, website         :d2, 2026-11-30, 2026-12-07
```

### 5. First move
查 I/Q-1M 有沒有 camera intrinsics 和 camera↔radar extrinsics（Step 1）。C baseline、FOV mask、Figure B 全部卡在這一件事上，而且答案會決定要不要多花一週自己做標定。

---

## Changelog
- 2026-09-24 — 初版。決定：先下載 6 條訓練軌跡子集；相機 augmentation 走 physics 保底 + Cosmos 限時試；所有 BEV 用 GRT 原生 polar 網格。
- 2026-09-24 — grill-me 後修訂：不下載 GRT 訓練軌跡（in-sample 洩漏）；fusion 改用 GRT 沒看過的 7 條 test 軌跡（outdoor 3 + bike 4），按 5 個地點做 5-fold；加入 bike test 下載（151 GiB）與 bike 上的 GRT 驗證；clean 主張降級為「C+R 不比 R 差」；rain/snow 維持模擬並明確標示；headline 等結果再定（風險已記錄）。
- 2026-09-24 — Step 1 完成：I/Q-1M 沒有相機 calibration（新增 Step 1b 自我標定）；HFOV 估計 83–85°；Step 2 bike 下載 + GRT eval 已在背景執行。
- 2026-09-24 — 統一的 eval 驗證通過（R 對上作者 ≤ 0.008%，bike 也對上）；Table 3 的部分失效列改用扇區遮擋（beam dropout 太弱）。
- 2026-09-25 — Fusion pilot（R+L，fold fifth）：遮擋 60° 時 LR 0.698 m，L 1.848 m、R 1.145 m；LiDAR 全掉光時加入感測器健康檢查（→ 1.179 m，只比 R 差 3%）；訓練步數改成 8k。剩下 4 個 fold 等 C 接上後再跑。
- 2026-09-26 — 下載其餘全部 I/Q-1M（outdoor + bike train、indoor，約 2.3 TiB，`scripts/download_iq1m_all.sh`）。fusion 仍只用 7 條 held-out 軌跡訓練。
- 2026-09-27 — C baseline 改成 Depth Pro + 地面尺度校正（DA V2 在 fifth 上 8.0 m，尺度錯約 5 倍）。H = 每個平台一個常數，取自訓練軌跡的 LiDAR 離地高度（手持約 1.00 m、腳踏車約 1.12 m）；自己拍的資料用實際量的高度。
