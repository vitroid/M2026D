# M2026D (旧 BrCH) 研究ノート：実在低 $T_c$ 分子による包接水和物 Phase Change Agent の設計則と多段構造相転移

> **作成日**: 2026-12-08  
> **関連プロジェクト**:
> - `../vdwp` (`vdwp.cage` 3D 格子場＋6D QMC 適応重点サンプリング積分エンジン、`vdwp.eos` Peng–Robinson EOS + バイナリ VLE 凸包)
> - `../M2026` (Matsumoto 2026, ChemRxiv: 混合ハイドレートのグランドポテンシャル相図・閉鎖系 3D 共存定式化)
> - `../M2026C` (高速高精度ケージ積分アルゴリズム論文：単占有＋原子多重占有)
> - `../M2026E` (臭素 $\text{Br}_2$ 専用拠点：ハロゲン結合・分極・柔軟格子による TS-I 安定化と相挙動)

---

## 1. 研究の核心と主要な発見（論文の 4 本柱）

MT2022（Matsumoto & Tanaka, *Energy Fuels* **36**(18), 10667–10674, 2022, DOI: `10.1021/acs.energyfuels.2c01337`）では、正方晶 **TS-I**（$P4_2/mnm$, 172 水分子）を誘起する仮想ゲスト $Q$ を **Phase Change Agent** として提唱したが、① 仮想分子・等方単一ケージ半径近似、② 理想気体近似（気液転移 VLE を無視）という制約があった。

本研究では、`vdwp.cage` による全原子 3D TIP4P/Ice ポテンシャル場＋6D QMC 積分、**全 9 種類の結晶学的 Wyckoff ケージの厳密分離**、および **Peng–Robinson EOS + 厳密バイナリ VLE 凸包 + 空ハイドレート体積項 $V_m^S \Delta P$** を組み合わせ、延べ 46 種類（Wave-1 31 分子＋Wave-2 低 $T_c$ 25 分子、重複除く）の実在低反応性分子を体系的にスクリーニングした。

### 発見 ①：Phase Change Agent の「3 軸設計則」
実在分子が VLE に阻害されずに TS-I および多段構造相転移（`CS-I <-> TS-I <-> CS-II`）を誘起するには、以下の **3 条件の同時成立**が必要である：
1. **立体ケージ選択性コリドー**：$f_{14}-f_{15} \approx 11\text{–}14\,\text{kJ/mol}$、$f_{15}-f_{16} \approx 3.7\text{–}4.5\,\text{kJ/mol}$（または sI/sII 境界型の $f_{14}-f_{15}\approx 7\text{–}11$, $f_{15}-f_{16}\approx 1.6\text{–}2.0\,\text{kJ/mol}$）。
2. **TS-I 固有の Wyckoff `8i`/`8j` 14 面体分裂による選択的安定化**（下記発見 ②）。
3. **低臨界温度（$T_c \lesssim 375\text{–}400\,\text{K}$）による VLE 化学ポテンシャル頭打ちの回避**（下記発見 ③）。

### 発見 ②：TS-I 14 面体の Wyckoff `8i`/`8j` 分裂と「プロパン陰性対照」
MT2022 で同一とみなされていた `CS1-14` と `TS1-14` を厳密解析したところ、TS-I（$P4_2/mnm$）の 16 個の 14 面体（$5^{12}6^2$）は **2 種類の 8-fold Wyckoff サイト（各 8/172 水）** に分裂している：
- **`TS1-14(8i)`**：腰回りがやや狭い（$r_{\min}=3.933\,\text{Å}$, $q_{25}=4.023\,\text{Å}$ vs `CS1-14` $4.065\,\text{Å}$）、長軸が長い（$r_{\max}=4.767\,\text{Å}$）。
- **`TS1-14(8j)`**：立体反発が最も効く下位四分位壁半径が **`CS1-14` より $+0.062\,\text{Å}$ 広い**（$q_{25}=4.127\,\text{Å}$, $r_{\max}=4.720\,\text{Å}$）。

このわずか $+0.062\,\text{Å}$ の幾何差により：
- かさ高い四面体／含フッ素エタン系（`CF3Cl`, `CH3CF3`, `CH2FCF3`, `CHF2CHF2`, `CF3Br`）は `TS1-14(8j)` で **$-2.2\text{〜}-6.1\,\text{kJ/mol}$ 強く安定化**され、TS-I 熱力学窓幅 $W_{\text{TS1}}$ が等方近似の $0.2\text{–}2.4\,\text{kJ/mol}$ から **$6.0\text{–}9.8\,\text{kJ/mol}$ へ劇的に拡大**する。
- 逆に、等方 $f_{14}$ 近似では偽の TS-I 窓（$W_{\text{iso}}=1.45\,\text{kJ/mol}$）が出てしまう**プロパン (`C3H8`)** は、Wyckoff `8i/8j` を入れると $\Delta(8i)=+0.24, \Delta(8j)=+0.99\,\text{kJ/mol}$ と不安定化されて **$W_{\text{wyk}} = 0.00$ に完全消滅**する（プロパンが実験で sII のみを作り TS-I を作らない事実と完全一致）。
- 小型パートナーガス（`CH4`, `CO2`, `Xe`, `C2H6`）の 14 面体平均差は $-0.10\text{〜}0.00\,\text{kJ/mol}$ と無視小。

### 発見 ③：実在流体 PR-EOS + VLE による高 $T_c$ 候補の淘汰と低 $T_c$ 本命群の特定
- 理想気体近似で上位だった高 $T_c$ 分子（`CH2Cl2` $T_c=510\,\text{K}$, `C2H5Cl` $460\,\text{K}$, `CH3I` $528\,\text{K}$）は $P \lesssim 1\,\text{bar}$ で液化し、液体ポインティング項では 1→1000 bar で $\mu^{\text{PR}}$ が $+5\text{–}6\,\text{kJ/mol}$ しか上がらない。二成分系でも VLE タイラインにピン止めされ、**理想気体で見えた混合 TS-I は実在流体では全滅**する。
- 一方、低 $T_c$ 分子（`CF3Cl` $302\,\text{K}$, `CH3CF3` $346\,\text{K}$, `CH2FCF3` $374\,\text{K}$, `CHF2CHF2` $392\,\text{K}$, `c-C3H6` $398\,\text{K}$）は $P \gtrsim 35\,\text{bar}$ でパートナー（`CO2`, `C2H6`, `CH4`, `Xe`）と**完全に単相（VLE なし）の超臨界／高密度流体**を形成し、10–50 MPa で広い TS-I 領域に到達する。

### 発見 ④：$\text{Br}_2$ との決定的対比（本論文では比較対照節、精密研究は `../M2026E` へ分離）
- 2-site Singer LJ および Dureckova–Woo–Alavi (*J. Chem. Phys.* **144**, 044501, 2016) の $\text{O}\cdots\text{Br}$ Buckingham（$A=53416\,\text{kcal/mol}, B=3.1890\,\text{Å}^{-1}, C=1863.5\,\text{Å}^6\cdot\text{kcal/mol}$）＋5-site 静的 $\sigma$-hole を剛体 TIP4P/Ice 全 6 ケージで評価した結果、Buckingham 化で $P_{\text{diss}}$ は 96→19 kPa へ 5 倍改善するものの、細長い棒状形状ゆえ $f_{14}-f_{15}=4.9\text{–}5.2\,\text{kJ/mol}$・$\Delta(8j)=-0.49\,\text{kJ/mol}$ に留まり **$W_{\text{wyk}}=0.00$（TS-I 不発現）** となる。
- $\text{Br}_2$ の TS-I は対ポテンシャル＋剛体格子では再現できない「方向性ハロゲン結合（分極・電荷移動）＋水格子緩和」という**異質な多体機構**に依存し、かつ $T_c=588\,\text{K}$ ($P_{\text{sat}}=8.05\,\text{kPa}$) の極端な VLE 制約を受ける。これに対し本研究で発見した含フッ素・環状系は、純粋に立体選択性＋Wyckoff `8j` 幾何＋低 $T_c$ によって汎用的に設計可能な「実用的 Phase Change Agent」である。

---

## 2. 定量データ・実験提案条件まとめ（全 9 ケージ厳密 Wyckoff 版, $T = 273.15\,\text{K}$）

使用した 9 種類の結晶学的ケージアンサンブル（すべて TIP4P/Ice, $h=0.12\,\text{Å}$, Ewald $\alpha=0.36\,\text{Å}^{-1}$, $M=4$ プロトン無秩序配置平均、キャッシュ先 `~/.cache/brch/fields/`）：
- `CS1` (46 $\text{H}_2\text{O}$)：`CS1-12` (2), `CS1-14` (6)
- `CS2` (136 $\text{H}_2\text{O}$)：`CS2-12` (16), `CS2-16` (8)
- `TS1` (172 $\text{H}_2\text{O}$)：`TS1-12a` (8), `TS1-12b` (2), `TS1-14(8i)` (8), `TS1-14(8j)` (8), `TS1-15` (4)
- 競合相として `HS1` (80 $\text{H}_2\text{O}$) も常時チェック済み（本条件では未出現）。

### 実験解離圧厳密アンカー（全 9 ケージ Wyckoff + PR-EOS, $T = 273.15\,\text{K}$）
各純成分の文献実験解離圧 $P_{\text{diss}}^{\text{exp}}(273.15\,\text{K})$（`CH3CF3` は Hashimoto et al., *J. Chem. Eng. Data* **55**, 4951, 2010, DOI: `10.1021/je100528u` の厳密四重点 $Q_2 = (283.33\,\text{K}, 0.838\,\text{MPa})$ に直接整合）から決定した単一結合補正 $\delta f_i$：
- パートナー：`CO2` ($12.56\,\text{bar}$, Sloan & Koh, CS-I) $\to -3.901\,\text{kJ/mol}$、`C2H6` ($5.20\,\text{bar}$, CS-I) $\to -2.267\,\text{kJ/mol}$、`CH4` ($25.60\,\text{bar}$) $\to -1.602\,\text{kJ/mol}$
- 候補分子：
  - `CH3CF3` (HFC-143a)：Hashimoto (2010) $Q_2 = (283.33\,\text{K}, 0.838\,\text{MPa}) \to P_{\text{diss}}(273.15\,\text{K}) = 0.841\,\text{bar}$ ($\Delta_{\text{hyd}} H = 145.3\,\text{kJ/mol}$ vs 実験 $\approx 140\,\text{kJ/mol}$) $\to$ OPLS-AA **$-8.90\,\text{kJ/mol}$** / GAFF **$-6.40\,\text{kJ/mol}$** (CS-II)
  - `CF3Cl` (R-13, Kubota et al. 1984, $3.50\,\text{bar}$, CS-II) $\to$ OPLS-AA **$-6.64\,\text{kJ/mol}$** / GAFF **$-4.72\,\text{kJ/mol}$**
  - `c-C3H6` (Majid, Garg & Davidson 1969, $0.65\,\text{bar}$, CS-II) $\to$ OPLS-AA **$-6.67\,\text{kJ/mol}$** / GAFF **$-5.79\,\text{kJ/mol}$**

### 代表的 Phase Change Agent 候補（全分子厳密アンカー・自由パラメータ 0 版 / 統一 $\delta f_{\text{agent}}=-6.0$ 版を併記）
`CO2` を $-3.901\,\text{kJ/mol}$ に厳密アンカーすることで、旧図版にあった 15–400 bar の不要な水相ポケットは完全に解消された。
- **`CH3CF3` (R-143a, 非オゾン破壊 HFC, 最有力)**：$T_c=345.9\,\text{K}$、$W_{\text{wyk}} \approx 7.9\text{–}8.5\,\text{kJ/mol}$、純系 TS-I `212–1329 bar`（Hashimoto 2010 の 10 MPa までの sII 観測と完全整合；統一 −6.0 では `599–1675 bar`）。
  - **`CH3CF3 + CO2`**：VLE 上限 ~32 bar。全アンカー（自由パラメータ 0）では **36 bar (3.6 MPa) から**単相 `CS1 -> TS1 -> CS2`（50 bar `y = 0.337–0.417` 幅 8 mol%、100 bar 幅 **23 mol%**、200 bar `y = 0.307–0.779` 幅 **47–62 mol%**、500 bar `CS1 -> TS1`）。統一 −6.0 でも 200–500 bar で単相 `CS1 -> TS1 -> CS2`（500 bar 幅 34 mol%）。
  - **`CH3CF3 + C2H6`**：VLE 上限 ~21 bar。全アンカーでは **23 bar (2.3 MPa) から**単相 `CS1 -> TS1 -> CS2`（50 bar `y = 0.558–0.754` 幅 **20 mol%**、100 bar 幅 **25–29 mol%**、200 bar 幅 **36–40 mol%**）。統一 −6.0 でも 100–500 bar（500 bar 幅 15 mol%）。
- **`CF3Cl` (R-13, 最広域単相)**：$T_c=302.0\,\text{K}$、$W_{\text{wyk}} \approx 8.4\text{–}9.8\,\text{kJ/mol}$、純系 TS-I `605–1896 bar`（全アンカー）。
  - **`CF3Cl + C2H6`**：約 20–22 bar のごく薄い VLE レンズを除き全域単相。全アンカー（$-6.64\,\text{kJ/mol}$）で **50 bar (5 MPa) から**単相 `CS1 -> TS1 -> CS2`（200 bar 幅 8–9 mol%、500 bar `y = 0.719–0.940`, **幅 22 mol%**）。
- **`c-C3H6` (シクロプロパン, 非ハロゲン境界候補)**：$T_c=398.3\,\text{K}$、$W_{\text{wyk}} \approx 0.4\text{–}1.5\,\text{kJ/mol}$（窓が狭く +1.0% 格子膨張で $W_{\text{wyk}}=0$ へ消失するため Tier-2 境界候補）。
- **その他の大型 Wyckoff 候補**：`CHF2CHF2` (R-134, $W_{\text{wyk}}=9.72$), `CH2FCF3` (R-134a, $W_{\text{wyk}}=5.10\text{–}7.10$, 下記 Katsuta 2013 検証参照), `CF3Br` ($W_{\text{wyk}}=9.83$, 記録的 $\Delta(8j)=-6.05\,\text{kJ/mol}$)。

### Katsuta ら (2013) 純 HFC-134a (`CH2FCF3`) 高圧 65 MPa 構造相転移のゼロパラメータ検証
Hashimoto et al. (2010) の実験四重点 $Q_2 = (283.19\,\text{K}, 0.416\,\text{MPa})$ の 1 点のみに $\delta f$ をアンカー（OPLS-AA: $-10.47$, GAFF: $-8.37\,\text{kJ/mol}$；65 MPa 転移への調整なし）し、Katsuta, Suzuki, Matsumoto, Hashimoto, Sugahara & Ohgaki (*J. Chem. Eng. Data* **58**, 1785, 2013, DOI: `10.1021/je400143m`) の 0.4–293 MPa 実験を予測検証した：
1. **sII 負勾配の定量的再現**：$Q_2$ ($283.19\,\text{K}$) から高圧側へ伸びる sII 三相解離曲線 $H\text{–}L_w\text{–}L_{\text{HFC}}$ の負の $dT/dP$ 勾配が、Katsuta (2013) の実験転移点 **$(65 \pm 1\,\text{MPa}, 282.2 \pm 0.1\,\text{K})$** の直上（誤差 $\sim 0.1\,\text{K}$）を通過し、Clausius–Clapeyron 解離エンタルピーも $143.5\,\text{kJ/mol}$（実験 $\sim 140$）と一致。
2. **高圧勾配折れ曲がり（`CS2 -> TS1`）の予言と格子緩和の挟み込み**：剛体 OPLS-AA は **99 MPa (280.9 K)** で `CS2 -> TS1`（183 MPa で `TS1 -> CS1`）、+1.0% 格子呼吸は **27 MPa (283.3 K)** で `CS2 -> TS1`（273 K で 87 MPa に `TS1 -> CS1`）を予言し、実験値 **65 MPa (282.2 K)** が両者の中央（約 +0.5% 格子緩和, $\Delta r \approx +0.02\,\text{Å}$）に綺麗に収まる。GAFF でも $W_{\text{wyk}} = 7.10\,\text{kJ/mol}$・228 MPa で `CS2 -> TS1` を再現。
3. **ラマン分光との整合と高圧 in-situ PXRD 検証提案**：TS-I（100 MPa, 280 K）では `14i=99.6%`, `14j=99.9%`, `15=100%`, `12a=0.0%` と小ケージ占有率 0%・大ケージ（80% が 14 面体）のみ占有となるため、ラマン分光だけでは sI と識別困難である。Katsuta ら (2013) が 65 MPa 以上で発見した高圧相（あるいは 65–160 MPa の中間域）が実は **TS-I** である可能性を、高圧 in-situ 粉末 XRD による直接検証課題として提示できる。
- **sI/sII 境界候補**：`CHF2Cl` (R-22, `CH4` @ 200 bar 単相で 3 段転移 `CS1->CS2->TS1->CS1`), `CH3CHF2` (R-152a), `CH2FCH2F` (R-152)。

### 温度依存性（$T = 260, 273.15, 280\,\text{K}$；全 9 ケージ QMC ヒストグラム＋自動氷/液水相切替）
実験解離圧・$Q_2$ アンカー $\delta f_i$ を固定したまま `vdwp.cage.CageHistogram` から 255–285 K へ厳密評価した結果：
1. **Clausius–Clapeyron 外部検証（純系 $P_{\text{diss}}(T)$）**：
   - `CO2`：$7.44\,\text{bar}$ (260 K, 氷) $\to 12.62\,\text{bar}$ (273.15 K) $\to 30.52\,\text{bar}$ (280 K, 液水) — 実験曲線（~6.8 / 12.56 / ~29 bar）と高精度一致。
   - `C2H6`：$2.88 \to 5.22 \to 12.50\,\text{bar}$ — 実験値（~2.7 / 5.20 / ~11.5 bar）と一致。
   - `CH3CF3`（Hashimoto $Q_2$ アンカー）：$0.44\,\text{bar}$ (260 K) $\to 0.84\,\text{bar}$ (273.15 K) $\to 3.80\,\text{bar}$ (280 K) $\to 8.38\,\text{bar}$ (283.33 K, $Q_2$)、$\Delta_{\text{hyd}} H = 145.3\,\text{kJ/mol}$（実験 $\approx 140\,\text{kJ/mol}$）。
   - `C3H8`（陰性対照）：260 K ($0.87\,\text{bar}$)、273.15 K ($1.71\,\text{bar}$)、280 K で上側四重点 $Q_2$ 超過（実験 $T_{Q_2}=278.8\,\text{K}$ を自然再現）かつ全温度 255–285 K で **$W_{\text{wyk}}(T) \equiv 0.00$**。
2. **本質的 Wyckoff 窓 $W_{\text{wyk}}(T)$ の温度不変性**：`CH3CF3` ($8.23 \to 8.40 \to 8.54\,\text{kJ/mol}$)・`CF3Cl` ($8.51 \to 8.39 \to 8.32\,\text{kJ/mol}$) とも 255–285 K 全域で 8 kJ/mol 超の広い窓を維持。
3. **実験到達温度窓（$T = 260\text{–}280\,\text{K}$；氷領域から液水 $+7\,^\circ\text{C}$ まで到達可能！）**：
   - **`CH3CF3 + CO2` / `CH3CF3 + C2H6`（全アンカー・自由パラメータ 0）**：Hashimoto (2010) $Q_2 = 283.33\,\text{K}$ を再現するため、**氷領域（260 K：17–26 bar から）だけでなく、液水領域 $T = 280\,\text{K}$ ($+7\,^\circ\text{C}$) でも $Q_2$ 融解せず 29–44 bar から単相 `CS1 -> TS1 -> CS2` が出現**する（280 K・200 bar で `CO2` 系幅 **31 mol%**、`C2H6` 系幅 **33 mol%**；285 K で $Q_2$ 超過により終端）。
   - **`CF3Cl + C2H6`（全アンカー）**：260 K で **11 bar (1.1 MPa)** から単相 TS-I（100 bar 幅 10 mol%）、273.15 K で **49 bar** から（500 bar 幅 21 mol%）、280 K では高 $y$ 側から液水が侵入するものの 220–500 bar で単相 TS-I（500 bar 幅 16 mol%）を維持。

### 力場クロスチェックと $\delta f$ の物理的起源（全 30 モデル × 9 ケージ検証, $T = 273.15\,\text{K}$）
1. **Tier-1 候補（`CH3CF3`, `CF3Cl`）の力場不変性**：
   - `CH3CF3`：OPLS-AA 基準 ($W_{\text{wyk}}=8.51$)、LJ-only ($q=0$: $5.05$)、幾何結合則 ($5.57$)、実験双極子 $\mu=2.34\,\text{D}$ ($7.19$)、GAFF Wang 2004 ($\mu=2.34\,\text{D}$: **$8.68$**; $1.14\times\mu$: **$10.35\,\text{kJ/mol}$**)、および +1.0% / +1.5% 格子膨張 ($5.39 / 4.37$) の**全 8 モデルで $\Delta(8j) = -1.79\text{〜}-2.95\,\text{kJ/mol}$・$W_{\text{wyk}} > 4.3\,\text{kJ/mol}$ を維持**。Wyckoff `8j` 安定化の主因は立体／分散項（$q=0$ で既に 5.05 kJ/mol）であり、静電双極子がさらに増幅する。
   - `CF3Cl`：OPLS-AA ($8.45$)、LJ-only ($10.15$)、幾何結合則 ($7.76$)、実験双極子 $\mu=0.50\,\text{D}$ ($9.06$)、GAFF (**$9.27$**)、GAFF + Cl $\sigma$-hole EP (**$9.19$**, $\Delta(8j)=-3.55$)、格子膨張 +1.0% / +1.5% ($5.33 / 3.55$) と**全 8 モデルで頑健**。
   - **陰性対照 `C3H8`（プロパン）**：OPLS-AA・GAFF・TraPPE-UA (1998)・+1.0% 膨張格子の**すべてで $\Delta(8j) > 0$・$W_{\text{wyk}} \equiv 0.00$**。
   - **境界候補 `c-C3H6`**：OPLS-AA / LJ-only / GAFF で $W_{\text{wyk}}=0.38\text{–}0.97\,\text{kJ/mol}$ に留まり、+1.0% 格子膨張で **$W_{\text{wyk}}=0.00$（CS-I へ消失）** となる（実験で純 `c-C3H6` が sII→sI へ直接転移する事実と整合し、`CH3CF3`/`CF3Cl` が明確に優位）。
2. **剛体格子近似の保守性と格子膨張の効果**：
   - GAFF はフッ素 $\sigma_{\text{F}}=3.118\,\text{Å}$（OPLS-AA $2.95\,\text{Å}$ より $+0.17\,\text{Å}$ 大）のため剛体 14/15 面体で反発が増し、$f_{15}-f_{16}$ が $+1.5\text{–}1.9\,\text{kJ/mol}$ 増加して混合 TS-I 出現圧が ~1000 bar 側へシフトする。
   - 逆に、現実の柔軟格子呼吸（+1.0% 等方膨張、$\Delta r \approx +0.04\,\text{Å}$）を入れると、狭い 14/15 面体が `CS2-16` より選択的に緩和し（`CS1-14` で $-2.3\text{〜}-2.6\,\text{kJ/mol}$）、**全分子厳密アンカー下でも 273.15 K・50 bar (5 MPa) で `CH3CF3 + CO2`（幅 28 mol%）および `CH3CF3 + C2H6`（幅 16 mol%）に単相 `CS1 -> TS1 -> CS2` が出現**する。すなわち剛体格子予測は出現圧について保守的である。
3. **$\delta f$ の物理的起源（3D 電場直接評価＋水モルあたり化学ポテンシャル収束）**：
   - 3D TIP4P/Ice ケージ内平均電場（$r \le 1.2\,\text{Å}$）は $E_{\text{rms}} = 0.28\text{–}0.75\,\text{V/nm}$ であり、ゲスト誘起分極 $-\frac{1}{2}\alpha\langle E^2\rangle$ は $-0.01\text{〜}-0.05\,\text{kJ/mol}$ と微小。一方、強双極子 `CH3CF3` ($\mu=2.34\,\text{D}$) のホスト水反応場は約 $-1.0\,\text{kJ/mol}$ に達する。
   - OPLS-AA から GAFF（より深い $\epsilon_{\text{C}}, \epsilon_{\text{F}}$）へ変えるだけで必要シフト $-\delta f_{\text{anchor}}$ は `CH3CF3` で $8.91 \to 6.40\,\text{kJ/mol}$、`CF3Cl` で $6.66 \to 4.72\,\text{kJ/mol}$ へ大幅減少する（GAFF 版 `CH3CF3` でも 1000 bar で単相 `CS1 -> TS1 -> CS2` を再現：`C2H6` 幅 15.1 mol%）。
   - さらに各結晶の大型ケージ水比 $\nu_c$（CS-I: $6/46$, CS-II: $8/136$）を掛けた**水 1 モルあたりオフセット $-\nu_c \delta f_{\text{anchor}}$** へ換算すると、`CO2` ($0.51$), `C2H6` ($0.30$), `CH3CF3` ($0.52$ / GAFF $0.38$), `CF3Cl` ($0.39$ / GAFF $0.28$), `c-C3H6` ($0.39$ / GAFF $0.34$), `C3H8` ($0.31$ / GAFF $0.35\,\text{kJ/mol H}_2\text{O}$) と**全分子が共通の $\sim 0.3\text{–}0.5\,\text{kJ/mol H}_2\text{O}$ 帯（GAFF で $0.28\text{–}0.38$）へ収束**する。CS-II 候補の $|\delta f|$ が見かけ上 2 倍大きく見える主因は、CS-II の化学量論比 $136/8 = 17$（CS-I $46/6 = 7.67$ の 2.2 倍のてこ比）と剛体 TIP4P/Ice + Lorentz–Berthelot 異種分散・$\Delta\mu_0$ 基準差である。

---

## 3. コード・データ・図版インベントリ

- **ソースコード (`src/brch/`)**：
  - `field_cache.py`：Dropbox 外キャッシュ `~/.cache/brch/fields/` の読み書き（全 9 ケージ・36 `.npz` 構築済み）
  - `phase_agent.py`：MT2022 座標・構造判定・理想気体スクリーニング
  - `br2_models.py`：$\text{Br}_2$ 2-site LJ / $\sigma$-hole および標準パートナーガス 6 種
  - `halocarbons.py`：Wave-1 31 分子ライブラリ（既知実験純構造 20/20 = 100% 一致）
  - `low_tc_library.py`：Wave-2 低 $T_c$ 25 分子ライブラリ＋NIST 臨界定数
  - `real_fluid.py`：PR-EOS + バイナリ VLE 凸包 + $V_m^S \Delta P$ + Wyckoff `8i/8j` ソルバー
- **主要スクリプト (`scripts/`)**：
  - `run_br2_study.py`, `screen_halocarbons.py`, `run_real_fluid_analysis.py`, `run_wyckoff_real_fluid.py`, `screen_low_tc.py`, `run_br2_buckingham.py`, `check_structure_specific_12hedra.py`, `plot_flagship_py_diagrams.py`, `run_temperature_dependence.py`, `run_forcefield_and_deltaf_study.py`, `verify_katsuta_hfc134a.py`
- **主要データ (`results/`)**：
  - `br2_study.json`, `halocarbon_screening.json`, `real_fluid_analysis.json`, `ts1_wyckoff_14hedra.json`, `real_fluid_wyckoff_analysis.json`, `low_tc_screening.json`, `br2_buckingham_study.json`, `structure_specific_12hedra.json`, `flagship_full_wyckoff_summary.json`, `temperature_dependence.json`, `forcefield_and_deltaf_study.json`, `katsuta_hfc134a_validation.json`
- **生成済み図版 (`results/`)**：
  - `halocarbon_mt2022_map.png`（Wave-1 31 分子マップ）
  - `low_tc_phase_agent_map.png`（Wave-2 低 $T_c$ 3 軸設計マップ＋Wyckoff `8i/8j` 分裂図）
  - `flagship_py_phase_diagrams.png`（全 9 ケージ厳密 Wyckoff + パートナー厳密アンカー + 統一 $\delta f_{\text{agent}}=-6.0$ $P$–$y$ 相図 2×2）
  - `flagship_py_fully_anchored.png`（全分子 $P_{\text{diss}}^{\text{exp}}$ 厳密アンカー・自由パラメータ 0 版 $P$–$y$ 相図 2×2）
  - `flagship_delta_f_sensitivity.png`（パートナー厳密アンカー下での $-\delta f_{\text{agent}} \in [4, 10]\,\text{kJ/mol}$ ロバスト性）
  - `temperature_dependence_py_grid.png`（$T = 260, 273.15, 280\,\text{K}$ 4×3 $P$–$y$ 相図グリッド）
  - `temperature_dependence_summary.png`（255–285 K の $W_{\text{wyk}}(T)$ および単相 TS-I 組成幅推移）
  - `forcefield_wyckoff_validation.png`（OPLS-AA / GAFF / TraPPE-UA / LJ-only / 幾何結合則 / Cl $\sigma$-hole / 格子膨張の Wyckoff `8j` & $W_{\text{wyk}}$ 検証）
  - `deltaf_physical_origin.png`（OPLS-AA vs GAFF の $\delta f$ 比較と水 1 モルあたり化学ポテンシャルオフセットの普遍収束）
  - `katsuta_hfc134a_pt_validation.png`（Katsuta 2013 純 HFC-134a 65 MPa 転移のゼロパラメータ $P$–$T$ 検証図）

---

## 4. 論文化に向けた残タスク（M2026D 移行後）

1. [x] **改名後の環境更新**：`Makefile` の `UV_PROJECT_ENVIRONMENT` を `$(HOME)/.local/share/venvs/M2026D` へ更新し、`check-env`（`importlib.metadata` 対応）で `genice2 2.2.13.3`・`vdwp 0.3.0` を確認完了。
2. [x] **`CO2` 側の実験解離圧厳密アンカー**：`CO2` ($12.56\,\text{bar} \to -3.901\,\text{kJ/mol}$)・`C2H6` ($5.20\,\text{bar} \to -2.267\,\text{kJ/mol}$) および候補 3 分子の厳密アンカーを算出し、水相ポケット解消済み清書図版と自由パラメータ 0 版を生成完了。
3. [x] **温度依存性チェック（$T = 260, 273.15, 280\,\text{K}$）**：全 9 ケージ `vdwp.cage` ヒストグラム＋自動氷/液水切替で 255–285 K 解析を完了し、Clausius–Clapeyron 整合・260 K での低圧化（11–94 bar）・280 K の $Q_2$ カットオフを確認。
4. [x] **力場検証と $\delta f$ の物理的起源補強**：OPLS-AA / GAFF / TraPPE-UA / LJ-only / 幾何結合則 / 実験双極子 / Cl $\sigma$-hole / 格子膨張 (+1.0%, +1.5%) の計 30 モデル検証と 3D 電場誘起分極・反応場・水モル換算分解を完了。
5. [ ] **論文執筆（M2026D 本文・図版構成）**：上記 4 本柱＋温度依存性＋力場検証を統合した原稿構成・執筆。
6. [ ] **将来の独立論文メモ（M2026 × M2026D）**：`../M2026` のグランドポテンシャル閉鎖系 3D 共存相図を 3 結晶相（`sI` / `TS-I` / `sII`）へ拡張し、`CH3CF3 + CO2` や `CF3Cl + C2H6` における水比 $r$ 駆動の `sI -> TS-I -> sII` 相転移を描くのは、別論文（M2026F 等）として極めて有望。
