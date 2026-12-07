# M2026D 論文全体構成案

## 想定タイトル案（英語）
- **案 A（設計則＋実験提案を前面に）**：
  *Molecular Design Principles for Real-Molecule Phase Change Agents Inducing Tetragonal Structure I (TS-I) and Multistep Transitions in Mixed Clathrate Hydrates*
- **案 B（Wyckoff 分裂と実在流体 VLE を強調）**：
  *Realizing Tetragonal Structure I (TS-I) in Mixed Gas Hydrates with Low-Reactivity Fluorocarbons: Wyckoff Cage Splitting, Vapor–Liquid Equilibrium Limits, and Multistep Structural Transitions*

## 想定投稿先
- *Journal of Physical Chemistry B* / *Journal of Physical Chemistry C* / *Energy & Fuels*（MT2022 の直接の続編として *Energy & Fuels* または物理化学的メカニズム重視の *J. Phys. Chem. B/C* に極めて好適）
- 姉妹論文との棲み分け：
  - **MT2022** (*Energy Fuels* 2022)：仮想ゲスト $Q$・等方単一ケージ・理想気体による Phase Change Agent 概念提唱
  - **M2026C**：6D QMC 3D 場ケージ積分アルゴリズム（方法論基盤）
  - **M2026E**：$\text{Br}_2$ 固有のハロゲン結合・多体分極・柔軟格子による TS-I 安定化（独立論文へ分離）
  - **M2026D（本論文）**：**実在・低反応性分子による汎用 Phase Change Agent の 3 軸設計則、Wyckoff `8i/8j` 機構、実在流体 VLE 制約、実験提案条件（$T, P, y$）の確立**

---

## セクション別詳細構成

### Abstract（200–250 words）
- MT2022 で提唱された仮想 Phase Change Agent $Q$（TS-I を介した多段構造相転移の誘起剤）を、全原子 3D TIP4P/Ice ケージ積分＋全 9 結晶学的 Wyckoff ケージ分離＋Peng–Robinson EOS / 厳密バイナリ VLE 凸包により実在分子 46 種へ展開。
- 実在分子が VLE 頭打ちを回避して単相多段転移（`CS-I <-> TS-I <-> CS-II`）を発現するための **3 軸設計則**（① ケージ選択性コリドー、② TS-I 14 面体の Wyckoff `8i/8j` 分裂、③ 低臨界温度 $T_c \lesssim 375\text{–}400\,\text{K}$）を定式化。
- 非オゾン破壊 HFC である **`CH3CF3` (R-143a)** および最広域単相候補 **`CF3Cl` (R-13)** と `CO2` / `C2H6` の混合系において、氷領域から液水領域（$T = 260\text{–}280\,\text{K}$）・到達可能圧力（$2\text{–}50\,\text{MPa}$）で広い単相 TS-I 窓（10–62 mol%）が出現することを予言。プロパン陰性対照（$W_{\text{wyk}} \equiv 0$）、力場不変性（OPLS-AA / GAFF / TraPPE-UA / 格子膨張）、$\text{Br}_2$ との機構的対比、および既存の高圧 HFC 実験（Hashimoto et al. 2010; Katsuta et al. 2013）との接点まで一貫して提示。

---

### Section 1. Introduction
1. **包接水和物の構造選択則と多段相転移の意義**
   - 一般的なガスハイドレートは立方晶 CS-I ($Pm\bar{3}n$)・CS-II ($Fd\bar{3}m$) が大半だが、正方晶 **TS-I ($P4_2/mnm$, 172 $\text{H}_2\text{O}$)** は実験的に $\text{Br}_2$・ジメチルエーテル等ごく限られた系でしか報告されていない。
   - M2011・MT2022（Matsumoto & Tanaka 2011, 2022）で示された化学ポテンシャル平面性による構造選択則と、TS-I 親和ゲスト $Q$ を混合することで `CS-I <-> TS-I <-> CS-II` の多段相転移を自在に誘起する **Phase Change Agent** の概念。
2. **先行研究の空白と 2 つの核心的な問い**
   - 従来の理論研究（MT2022）の 3 つの限界：① 仮想分子・等方単一ケージ近似（`CS1-14` と `TS1-14` を同一視）、② 理想気体近似（実在流体の液化・VLE 頭打ちを無視）、③ $\text{Br}_2$ 以外の低反応性実在分子の未探索。
   - 既存の $\text{Br}_2$ 分子論研究（Schofield & Jordan 2009; Nguyen & Molinero 2013; Udachin et al. 2013; Dureckova et al. 2016, 2017）は単成分の構造・ハロゲン結合に集中し、混合相図や代替分子設計には踏み込んでいない。
   - **本論文の 2 つの問い**：
     1. 剛体対ポテンシャル＋実在流体 VLE の制約下で、なぜ $\text{Br}_2$ ではなく低 $T_c$ 含フッ素分子が汎用 Phase Change Agent として機能するのか？
     2. 実験（粉末 XRD / ラマン分光）で実際に単相 `CS-I <-> TS-I <-> CS-II` 転移を観測できる具体的な実在分子・相手ガス・$(T, P, y)$ 条件は何か？
3. **本論文の構成と主要成果の予告**

---

### Section 2. Theory and Computational Methods
1. **全 9 結晶学的 Wyckoff ケージを含む一般化 vdWP 定式化**
   - 競合 4 結晶相の厳密ケージ組成（`CS1`: 2×`CS1-12` + 6×`CS1-14` / 46 $\text{H}_2\text{O}$、`CS2`: 16×`CS2-12` + 8×`CS2-16` / 136 $\text{H}_2\text{O}$、`TS1`: 8×`TS1-12a` + 2×`TS1-12b` + 8×`TS1-14(8i)` + 8×`TS1-14(8j)` + 4×`TS1-15` / 172 $\text{H}_2\text{O}$、`HS1`: 競合チェック相 / 80 $\text{H}_2\text{O}$）。
   - 混合ゲスト占有による水化学ポテンシャル降下 $\Delta\mu_c^S(T, \boldsymbol{\mu})$ と、空ハイドレート体積項 $\mu_e^S(P) = \mu_e^S(P_0) + V_m^S(P - P_0)$（TIP4P/Ice 基準）。
   - 温度・圧力依存の氷 $\text{I}_h$／液水参照化学ポテンシャル $\mu_w^{\text{ref}}(T, P)$（Parrish–Prausnitz / Holder 定式化、`water_phase="auto"` による $T_{\text{ice}}(P)$ での自動相切替）。
2. **3D TIP4P/Ice ポテンシャル場＋6D QMC エネルギーヒストグラム積分（`vdwp.cage`）**
   - ゲスト非依存の 3D 場分解 $(\Phi_{12}, \Phi_6, \Phi_{\text{elec}}^{\text{Ewald}})$（$h = 0.12\,\text{Å}$, $\alpha = 0.36\,\text{Å}^{-1}$, 3 次 B-スプライン補間）と $M = 4$ プロトン無秩序配置平均（全 9 ケージ × 4 = 36 場）。
   - 温度非依存の状態密度ヒストグラム $g(w)$ による単一積分からの任意温度 $f_{i,c}(T)$ 厳密評価。
3. **実在流体熱力学（Peng–Robinson EOS ＋ 厳密バイナリ VLE 凸包）**
   - 純成分・二成分混合物のフガシティ $f_i(T, P, y)$ と、ギブズエネルギー凸包（Maxwell 共通接線）による厳密 VLE タイライン処理（不安定ループの自動除去と VLE ドーム境界の決定）。
   - 実験純解離圧 $P_{\text{diss}}^{\text{exp}}(273.15\,\text{K})$ への単一結合補正 $\delta f_i$ アンカー手続き（自由パラメータ 0 の較正法）。
4. **スクリーニング分子ライブラリと力場検証セット**
   - Wave-1（31 分子：C1/C2 ハロメタン・ハロエタン・フルオロアルケン＋対照群、既知実験純構造 20/20 = 100% 一致）と Wave-2（25 分子：低 $T_c \le 400\,\text{K}$ 標的群、重複除き計 46 分子）。
   - 力場検証セット：OPLS-AA 基準・LJ-only ($q=0$)・幾何結合則・実験双極子・GAFF (Wang et al. 2004)・Cl $\sigma$-hole EP・TraPPE-UA (Martin & Siepmann 1998)・等方格子膨張 (+1.0%, +1.5%)。

---

### Section 3. Results and Discussion

#### 3.1. Screening of Real Halocarbons & Discovery of TS-I Wyckoff `8i`/`8j` Cage Splitting
- **Wave-1 / Wave-2 スクリーニングの全体像**：既知実験純構造の 20/20 完全再現による全原子 6D ケージ積分モデルの妥当性検証。
- **結晶学的発見（TS-I 14 面体の Wyckoff `8i`/`8j` 分裂）**：
  - `TS1-14(8i)`（$q_{25}=4.023\,\text{Å}$, 細長）と `TS1-14(8j)`（$q_{25}=4.127\,\text{Å}$, `CS1-14` $4.065\,\text{Å}$ より $+0.062\,\text{Å}$ 広い）の幾何定量解析。
  - かさ高い含フッ素系（`CH3CF3`, `CF3Cl`, `CH2FCF3`, `CHF2CHF2`, `CF3Br`）では `8j` サイトが $-2.2\text{〜}-6.1\,\text{kJ/mol}$ 選択的に安定化され、固有 TS-I 窓 $W_{\text{wyk}}$ が等方近似の $0.2\text{–}2.4$ から $6.0\text{–}9.8\,\text{kJ/mol}$ へ劇的に拡大。
  - 12 面体 4 種（`CS1-12`, `CS2-12`, `TS1-12a/12b`）の厳密分離によるパートナーガス側への寄与確認（微小）。
- **決定的陰性対照としてのプロパン（`C3H8`）**：
  - 等方 14 面体近似では偽の TS-I 窓（$W_{\text{iso}} = 1.45\,\text{kJ/mol}$）が生じるが、Wyckoff `8i/8j` を導入すると $\Delta(8j) = +0.99\text{–}+1.25\,\text{kJ/mol}$ と不安定化され **$W_{\text{wyk}} \equiv 0.00$ へ完全消滅**（プロパンが実験で sII のみを作る事実と完全一致）。
- **図版**：**Figure 1**（Wave-2 低 $T_c$ 3 軸設計マップ＋Wyckoff `8i`/`8j` 分裂図：[low_tc_phase_agent_map.png](file:///Volumes/Caches/Dropbox/gitbox/M2026D/results/low_tc_phase_agent_map.png)）、**Table 1**（主要候補分子＋プロパン対照の物性・9 ケージ $f_c$・$\Delta(8i), \Delta(8j), W_{\text{iso}}, W_{\text{wyk}}$ 一覧）。

#### 3.2. Real-Fluid VLE Bottleneck and the Three-Axis Design Rule
- **理想気体近似の破綻（高 $T_c$ 分子の全滅）**：
  - 理想気体で上位だった `CH2Cl2` ($T_c=510\,\text{K}$), `C2H5Cl` ($460\,\text{K}$), `CH3I` ($528\,\text{K}$) は $P \lesssim 1\,\text{bar}$ で液化し、液体ポインティング項（$+5\text{–}6\,\text{kJ/mol}$ per 1000 bar）および二成分 VLE タイラインへのピン止めにより、混合 TS-I が完全に消失する機構を定量説明。
- **3 軸設計則の確立**：
  1. 立体ケージ選択性コリドー（$f_{14}-f_{15} \approx 11\text{–}14$, $f_{15}-f_{16} \approx 3.7\text{–}4.5\,\text{kJ/mol}$）
  2. Wyckoff `8j` 選択的安定化（$\Delta(8j) \lesssim -2\,\text{kJ/mol}$）
  3. 低臨界温度（$T_c \lesssim 375\text{–}400\,\text{K}$）による単相超臨界／高密度流体アクセス
- **比較対照としての実在 $\text{Br}_2$**：
  - 2-site Singer LJ および Dureckova–Woo–Alavi (2016) Buckingham ＋ 5-site 静的 $\sigma$-hole の剛体全 6 ケージ評価では、解離圧は 5 倍改善（$96 \to 19\,\text{kPa}$）するものの、棒状形状ゆえ $f_{14}-f_{15} = 4.9\text{–}5.2\,\text{kJ/mol}$, $\Delta(8j) = -0.49\,\text{kJ/mol}$ に留まり $W_{\text{wyk}} = 0.00$。さらに $T_c = 588\,\text{K}$ ($P_{\text{sat}} = 8.05\,\text{kPa}$) の極端な VLE 制約を受ける。
  - $\text{Br}_2$ の TS-I は多体電荷移動ハロゲン結合＋格子緩和という異質な機構に依存（別報 M2026E）する一方、本研究の低 $T_c$ 含フッ素系は汎用的な立体・幾何・臨界定数則で設計可能であることを明示。

#### 3.3. Real-Fluid $P$–$y$ Phase Diagrams and Multistep `CS-I <-> TS-I <-> CS-II` Transitions at $273.15\,\text{K}$
- **実験解離圧・$Q_2$ 厳密アンカー（自由パラメータ 0 較正）**：`CO2` ($12.56\,\text{bar} \to -3.90\,\text{kJ/mol}$)、`C2H6` ($5.20\,\text{bar} \to -2.27\,\text{kJ/mol}$)、`CH3CF3`（Hashimoto et al. 2010 $Q_2=(283.33\,\text{K}, 0.838\,\text{MPa}) \to 0.841\,\text{bar}$ at $273.15\,\text{K} \to -8.90\,\text{kJ/mol}$）、`CF3Cl` ($3.50\,\text{bar} \to -6.64\,\text{kJ/mol}$)、`c-C3H6` ($0.65\,\text{bar} \to -6.67\,\text{kJ/mol}$)。
- **先行実験の空白と直接接点**：純 `CH3CF3` は Hashimoto et al. (2010) により 10 MPa まで sII が確認されているのみ（我々の純系 `CS2 -> TS1` 予言は 21.2 MPa と完全整合）。また、近縁の純 HFC-134a (`CH2FCF3`, $W_{\text{wyk}}=6.01$) では Katsuta, Sugahara & Ohgaki (2013) が 65 MPa で高圧構造相転移を発見しており、本研究の C2-HFC 高圧転移域と強く呼応する（in-situ PXRD による CS-I vs TS-I 識別の重要性を指摘）。
- **4 つの代表混合系の $P$–$y$ 相図解析**：
  - **`CH3CF3 (R-143a) + CO2`**（非オゾン破壊 HFC・最有力）：VLE 上限 ~32 bar。全アンカー（自由パラメータ 0）で **36 bar (3.6 MPa) から**単相 `CS1 -> TS1 -> CS2`（50 bar 幅 8 mol%、100 bar 幅 **23 mol%**、200 bar 幅 **47–62 mol%**、500 bar `CS1 -> TS1`）。統一 −6.0 でも 200–500 bar で 34 mol%。
  - **`CH3CF3 (R-143a) + C2H6`**：VLE 上限 ~21 bar。全アンカーで **23 bar (2.3 MPa) から**単相 `CS1 -> TS1 -> CS2`（50–200 bar 幅 **20–40 mol%**）。
  - **`CF3Cl (R-13) + C2H6`**（最広域単相）：~20–22 bar のごく薄い VLE レンズを除き全域単相。全アンカーで **50 bar (5 MPa) から**単相 `CS1 -> TS1 -> CS2`（500 bar 幅 22 mol%）。
  - **`c-C3H6 + CO2`**（非ハロゲン境界例）：$W_{\text{wyk}}$ が狭く次節 3.5 で境界候補と位置づけ。
- **結合補正シフト $-\delta f_{\text{agent}} \in [4, 10]\,\text{kJ/mol}$ に対するロバスト性**：全系統にわたり単相 TS-I が連続的に残存することを実証。
- **図版**：
  - **Figure 2**：全 9 ケージ厳密 Wyckoff + PR-EOS + VLE $P$–$y$ 相図 2×2（[flagship_py_fully_anchored.png](file:///Volumes/Caches/Dropbox/gitbox/M2026D/results/flagship_py_fully_anchored.png) を本図、統一 −6.0 版 [flagship_py_phase_diagrams.png](file:///Volumes/Caches/Dropbox/gitbox/M2026D/results/flagship_py_phase_diagrams.png) を SI へ）
  - **Figure 3**：$-\delta f_{\text{agent}}$ 感度解析（[flagship_delta_f_sensitivity.png](file:///Volumes/Caches/Dropbox/gitbox/M2026D/results/flagship_delta_f_sensitivity.png)）

#### 3.4. Temperature Dependence Across the Ice Melting Point ($260\text{–}280\,\text{K}$) and Optimal Experimental Window
- **Clausius–Clapeyron 外部検証**：固定アンカーのまま 260–283.33 K を予測し、`CO2` ($7.44 / 12.62 / 30.52\,\text{bar}$)、`C2H6` ($2.88 / 5.22 / 12.50\,\text{bar}$)、`CH3CF3`（$\Delta_{\text{hyd}} H = 145.3\,\text{kJ/mol}$ vs Hashimoto 2010 実験 $\approx 140\,\text{kJ/mol}$）、`C3H8` の $Q_2$ 超過（実験 $278.8\,\text{K}$）を自然再現。
- **本質的 $W_{\text{wyk}}(T)$ の温度不変性**：255–285 K 全域で `CH3CF3` ($8.2\text{–}8.5\,\text{kJ/mol}$)・`CF3Cl` ($8.3\text{–}8.5\,\text{kJ/mol}$) は一定、`C3H8` は恒等的に $0.00$。
- **広い実験到達温度窓（氷領域 260 K〜液水領域 280 K）**：
  - **`CH3CF3 + CO2` / `CH3CF3 + C2H6`**（全アンカー）：260 K（17–26 bar から）、273.15 K（23–36 bar から）に加え、**液水 $+7\,^\circ\text{C}$ ($280\,\text{K}$) でも 29–44 bar から単相 `CS1 -> TS1 -> CS2`（200 bar 幅 31–33 mol%）が安定出現**し、285 K（$Q_2 = 283.33\,\text{K}$ 超）で終端。
  - **`CF3Cl + C2H6`**：260 K で **11 bar (1.1 MPa)** から単相 TS-I、273.15 K で 49 bar から、280 K でも 220–500 bar で TS-I を維持。
- **実験指針（Table 2）**：液水系（$273\text{–}280\,\text{K}$, $5\text{–}20\,\text{MPa}$）および粉末氷系（$260\text{–}270\,\text{K}$, $2\text{–}10\,\text{MPa}$）での組成掃引 in-situ PXRD / ラマン測定条件を具体提案。
- **図版**：
  - **Figure 4**：$T = 260, 273.15, 280\,\text{K}$ 4×3 $P$–$y$ 相図グリッド（全分子厳密アンカー版：[temperature_dependence_py_grid.png](file:///Volumes/Caches/Dropbox/gitbox/M2026D/results/temperature_dependence_py_grid.png)）
  - **Figure 5**：255–285 K における $W_{\text{wyk}}(T)$ と単相 TS-I 組成幅推移（[temperature_dependence_summary.png](file:///Volumes/Caches/Dropbox/gitbox/M2026D/results/temperature_dependence_summary.png)）

#### 3.5. Force-Field Cross-Check, Lattice Breathing, and Physical Origin of $\delta f$
- **力場不変性検証（計 30 モデル × 9 ケージ）**：
  - `CH3CF3` ($W_{\text{wyk}} = 4.37\text{–}10.35\,\text{kJ/mol}$)・`CF3Cl` ($3.55\text{–}10.15\,\text{kJ/mol}$) は OPLS-AA / LJ-only / 幾何結合則 / 実験双極子 / GAFF (Wang 2004) / Cl $\sigma$-hole / +1.0–1.5% 格子膨張の全条件で頑健。
  - 電荷ゼロでも $W_{\text{wyk}} \ge 5.05\,\text{kJ/mol}$ あることから、Wyckoff `8j` 選択性の本質は立体／分散項であり双極子静電がそれを増幅。
  - `C3H8` は OPLS-AA / GAFF / TraPPE-UA / 膨張格子のすべてで $W_{\text{wyk}} \equiv 0.00$。一方 `c-C3H6` は +1.0% 格子膨張で $W_{\text{wyk}} = 0.00$ へ消失し、Tier-1（`CH3CF3`, `CF3Cl`）と Tier-2（`c-C3H6`）の明確な階層化を達成。
- **剛体格子近似の保守性**：
  - GAFF の大きな $\sigma_{\text{F}} = 3.118\,\text{Å}$ は剛体壁反発を増幅して出現圧を上げる一方、現実の格子呼吸（+1.0% 等方膨張, $\Delta r \approx +0.04\,\text{Å}$）は狭い 14/15 面体を選択的に緩和し、273.15 K・全分子厳密アンカー下でも **`CH3CF3 + CO2`（幅 28 mol%）および `CH3CF3 + C2H6`（幅 16 mol%）の単相 `CS1 -> TS1 -> CS2` を 50 bar (5 MPa) へ引き下げる**。
- **$\delta f$ の物理的起源の定量分解**：
  - 3D TIP4P/Ice ケージ内 RMS 電場は $0.28\text{–}0.75\,\text{V/nm}$ でゲスト誘起分極は微小（$-0.01\text{〜}-0.05\,\text{kJ/mol}$）だが、強双極子 `CH3CF3` のホスト水反応場は約 $-1.0\,\text{kJ/mol}$ に達する。
  - OPLS-AA $\to$ GAFF で $-\delta f_{\text{anchor}}$ は `CH3CF3` で $8.91 \to 6.40\,\text{kJ/mol}$、`CF3Cl` で $6.66 \to 4.72\,\text{kJ/mol}$ へ大幅低下（GAFF `CH3CF3` でも 1000 bar で単相 `CS1 -> TS1 -> CS2` を再現）。
  - さらに大型ケージ水比 $\nu_c$ を掛けた水 1 モルあたりオフセット $-\nu_c \delta f_{\text{anchor}}$ は全 6 分子で $0.28\text{–}0.52\,\text{kJ/mol H}_2\text{O}$（GAFF で $0.28\text{–}0.38\,\text{kJ/mol H}_2\text{O}$）の共通帯へ収束（CS-II の $136/8 = 17\times$ てこ比と剛体 TIP4P/Ice 分散・$\Delta\mu_0$ 基準差で完全説明）。
- **図版**：
  - **Figure 6**：力場・電荷・結合則・格子膨張クロスチェック（[forcefield_wyckoff_validation.png](file:///Volumes/Caches/Dropbox/gitbox/M2026D/results/forcefield_wyckoff_validation.png)）
  - **Figure 7**：$\delta f$ の物理的起源と水モルあたり化学ポテンシャル収束（[deltaf_physical_origin.png](file:///Volumes/Caches/Dropbox/gitbox/M2026D/results/deltaf_physical_origin.png)）

#### 3.6. Zero-Parameter Validation Against Katsuta et al. (2013): Pure HFC-134a High-Pressure Transition at 65 MPa
- **実験ベンチマークとの直接突合**：純 HFC-134a (`CH2FCF3`, $W_{\text{wyk}}=5.1\text{–}7.1\,\text{kJ/mol}$) を Hashimoto et al. (2010) の $Q_2 = (283.19\,\text{K}, 0.416\,\text{MPa})$ の 1 点のみにアンカーし、Katsuta et al. (2013, *J. Chem. Eng. Data* **58**, 1785) の高圧三相解離曲線（〜293 MPa）をゼロパラメータ予測。
- **3 つの決定的検証結果**：
  1. 低圧 sII 相の負の $dT/dP$ 勾配が実験転移点 $(65 \pm 1\,\text{MPa}, 282.2 \pm 0.1\,\text{K})$ のほぼ真上（誤差 $\sim 0.1\,\text{K}$）を通過。
  2. 急峻な正勾配への折れ曲がり（`CS2 -> TS1`）は剛体 OPLS-AA で 99 MPa、+1.0% 格子呼吸で 27 MPa に予言され、実験の 65 MPa が現実的な ~+0.5% 格子緩和（$\Delta r \approx +0.02\,\text{Å}$）の中央に収まる。
  3. 高圧 TS-I 相の占有率は `14i/14j/15` $\approx 99.6\text{–}100\%$、小ケージ `12a` $= 0\%$ であり、ラマン分光だけでは「大ケージのみ占有する sI」と区別困難。**Katsuta らの 65–160 MPa 高圧相自体に TS-I が潜んでいる可能性**を、高圧 in-situ PXRD 検証の直接ターゲットとして提案。
- **図版**：**Figure 8**（[katsuta_hfc134a_pt_validation.png](file:///Volumes/Caches/Dropbox/gitbox/M2026D/results/katsuta_hfc134a_pt_validation.png) — あるいは Fig. 3/4 の直後へ配置し、本図 6–7 枚構成に整理可能）

---

### Section 4. Conclusions and Outlook
- 3 軸設計則（立体コリドー＋Wyckoff `8j`＋低 $T_c$）および第 4 の実験操作軸（氷融点近傍 $260\text{–}275\,\text{K}$）の総括。
- 実験検証の第一推奨系としての **`CH3CF3` (R-143a) + `CO2` / `C2H6`**（非オゾン破壊・入手容易・10–50 MPa あるいは 260 K で 3–10 MPa 級）と、最広域検証系 **`CF3Cl` (R-13) + `C2H6`**。
- 今後の展開：① 柔軟格子 MD／自由エネルギー計算による相境界の精密定量化、② $\text{Br}_2$ 固有の多体ハロゲン結合機構の独立解明（M2026E）、③ 閉鎖系グランドポテンシャル定式化（M2026）との統合による水比 $r$ 駆動の 3 相共存相転移設計。

---

### Supporting Information（SI）構成案
- **Table S1**：Wave-1 全 31 分子の OPLS-AA パラメータ、4 ケージ $f_c$、実験純構造との 20/20 照合表（`halocarbon_screening.json`）
- **Table S2**：Wave-2 全 25 低 $T_c$ 分子の NIST 臨界定数 $(T_c, P_c, \omega)$、6 ケージ $f_c$、$\Delta(8i), \Delta(8j), W_{\text{iso}}, W_{\text{wyk}}$（`low_tc_screening.json`）
- **Table S3**：12 面体 4 種（`CS1-12`, `CS2-12`, `TS1-12a`, `TS1-12b`）の構造依存 $f_{12}$ 一覧（`structure_specific_12hedra.json`）
- **Table S4**：$\text{Br}_2$（Singer LJ / 静的 $\sigma$-hole / Dureckova–Woo–Alavi Buckingham）の 6 ケージ比較表（`br2_study.json`, `br2_buckingham_study.json`）
- **Table S5**：全 30 力場・膨張モデル × 9 ケージの完全数値表および GAFF / +1.0% 膨張での混合相転移一覧（`forcefield_and_deltaf_study.json`）
- **Figure S1**：Wave-1 31 分子の MT2022 マップ（[halocarbon_mt2022_map.png](file:///Volumes/Caches/Dropbox/gitbox/M2026D/results/halocarbon_mt2022_map.png)）
- **Figure S2**：統一 $\delta f_{\text{agent}} = -6.0\,\text{kJ/mol}$ 版 2×2 $P$–$y$ 相図（[flagship_py_phase_diagrams.png](file:///Volumes/Caches/Dropbox/gitbox/M2026D/results/flagship_py_phase_diagrams.png)）
- **Note S1**：$T = 260\text{–}280\,\text{K}$ における空ハイドレート相対差 $\mu_e^S - \mu_e^{\text{CS1}}$ の温度依存性評価と剛体 3D 場スケーリング恒等式の導出
