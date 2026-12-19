# 姿勢制御モデルとシステム同定

[引き継ぎ概要](../../HANDOVER.md) · [収録仕様](experiment.md) · [解析](analysis.md) · [履歴・環境](repository.md)

## 1. 支持面動揺の参照モデル

基準にするSLXは [sonobe2025_figure3.slx](../../matlab_system_id/sonobe2025_figure3.slx)。園部・三浦2025の式(6)〜(9)とFig.3を参照した、支持面加速度 $a_s=\ddot X_s$（m/s²）から支持面に対する相対COM位置 $x_b$（m）への単一リンクの遅延付き閉ループモデル。支持面速度 $v_s=\dot X_s$ による視覚経路、位置・速度負帰還、反応遅延、支持面の慣性力と重力を含む。実際に台を動かす支持面実験と、台を固定したVR計測では入力経路が異なる。[生成コード](../../matlab_system_id/buildSonobeFigure3.m) · [参照資料と操作](../../matlab_system_id/SIMULINK_GUIDE.md)

$A=J_b/l_b+m_bl_b$ とする。既定の符号で、状態 $(\bar{x}_b,x_b,v_b)$、$v_b=\dot{x}_b$ を使った時間領域表現は次のとおり。トルク $N_a$ には遅延前の信号履歴が必要になる。

$$
\begin{aligned}
T_v\dot{\bar x}_b&=-\bar x_b-\gamma_v v_s,\\
\dot x_b&=v_b,\\
N_a(t)&=\{k_p(\bar x_b-x_b)-k_d v_b\}(t-t_d),\\
A\dot v_b&=m_b g x_b+N_a-m_bl_b a_s .
\end{aligned}
$$

身体ブロックは $1/(As^2-m_bg)$。$D=e^{-t_ds}$ として、[auditSonobeFigure3.m](../../matlab_system_id/auditSonobeFigure3.m) が照合する支持面加速度入力の伝達関数は次式。

$$
\frac{X_b(s)}{A_s(s)}
=\frac{-m_bl_b(T_vs+1)s-\gamma_v k_pD}
{s(T_vs+1)\{As^2+(k_p+k_ds)D-m_bg\}} .
$$

| 記号 | 意味と単位 | SLXの説明用既定値 |
| --- | --- | --- |
| $m_b,l_b,J_b$ | 身体の等価質量 kg、足関節からのCOM高さ m、慣性モーメント kg·m² | 60、0.9、8 |
| $g,A$ | 重力 m/s²、慣性項の係数 kg·m | 9.80665、約62.8889（式から計算） |
| $k_p,k_d$ | 位置・速度からトルクへのゲイン N、N·s | $10.53 A$（約662.22）、$3.97 A$（約249.67） |
| $K_p,K_d$ | 正規化ゲイン $k_p/A$（s⁻²）、$k_d/A$（s⁻¹） | 10.53、3.97 |
| $t_d$ | 反応遅延 s、Transport Delay | 0.155 |
| $T_v,\gamma_v$ | 視覚一次遅れの時定数 s、速度→目標位置の定常係数 s | 1、0.02 |
| `visual_sign` | 視覚経路の符号、無次元 | −1（式8・9に準拠、印刷図の経路を比べる場合は+1） |

モデルの既定値は説明用。論文配置版のトルクゲインを旧 [sonobe2025_explorer.slx](../../matlab_system_id/sonobe2025_explorer.slx) の正規化値と取り違えない。旧版は積分器で身体を組み、モデルワークスペースの `A` を別に保持するため、身体パラメータ変更時に更新が要る。新モデルは実ブロックにマスクを付け、身体分母に式を直接保存している。両生成関数は既存SLXを上書きしない。

原著図の符号と式の違いは既存資料に記録されている。既定−1での0.20 Hzの応答と14接続の照合は、2026-11-24にR2025bで記録され、式(9)との差は相対0.54338%。論文のCOM推定、5パラメータの周波数領域同定、安定性評価、VR実測とのSLX接続はこの経路では未実装。

## 2. 固定支持面での目標COM逆推定

12月の分析では支持面の慣性加振項をゼロにし、床反力から得た $x_b$ と固定PDを逆に使う。$G_g=m_b g/A$ として、[plot_reconstructed_target_com.py](../../2611/261130/plot_reconstructed_target_com.py) は

$$
\bar x_b(t)=x_b(t)+
\frac{K_d\dot x_b(t)+\{\ddot x_b-G_g x_b\}(t+t_d)}{K_p}
$$

を実装する。$K_p=10.53$ s⁻²、$K_d=3.97$ s⁻¹、$t_d=0.155$ sを固定し、身体値は各試行の質量・身長から計算する。[1211/analyze_target_com.py](../../2611/1211_seguchi_repeats/analyze_target_com.py) の `target_signal` は変位版 `orders=(0,)` を使用する。$t+t_d$ は同定した同期オフセットではなく、既定のモデル遅延を逆算するための将来サンプル。微分・平滑・境界処理に依存する推定量であり、観測された頭部変位・COP・直接COM加速度と区別する。

## 3. VR入力のモデル候補と結果

| 検討 | 入出力・固定値と同定値 | 根拠と限界 |
| --- | --- | --- |
| 11月の視覚速度→COM変位・速度・加速度 | $G_x=-k_p\gamma_vD/[(T_vs+1)\{(k_p+k_ds)D-m_bg\}]$。比較版は慣性項を省略し、固定 $K_p,K_d,t_d$、推定 $T_v,\gamma_v$。速度・加速度出力にはそれぞれ $s,s^2$ を掛ける。0.05〜0.70 Hzのゲインのみで比較 | [方法・式](../../2611/261121/com_output_model_comparison/method_and_equations.md)。別版では $s^2G_x$ を直接 $F_y/M$ と複素比較。[直接加速度比較](../../2611/261121/direct_com_acceleration_fit/acceleration_model_interpretation.md) |
| 11月の視覚加速度→直接COM加速度 | $T_v\dot a_{COM}+a_{COM}=-\gamma a_{visual}$。$T_v$（s）と $\gamma$（無次元）を推定。Pythonの周波数領域fitとMATLABの時間波形fitがある | [Pythonのモデル記録](../../2611/261121/visual_acceleration_first_order_fit/model_equation.md)。既存報告では複素FRFが不一致、ゲインだけでも最大約9%という記録。視覚速度→目標位置の式を2階微分すると入力は位置の3階微分になり、加速度→加速度の式は別仮説 |
| 12月の経験的FRF・離散時間同定 | 12/08のARX／ARMAX比較、12/10の視覚速度→COM変位の2次バンドパス＋遅延 $K(s/\omega_n)/(1+2\zeta s/\omega_n+(s/\omega_n)^2)e^{-s\tau}$。$K$（s）、$f_n$（Hz）、$\zeta$（無次元）、$\tau$（s）を推定 | [ARX／ARMAXコード](../../2611/261130/compare_1208_arx_armax.py) · [同定結果](../../2611/1210_ap_com_identification/model.json)。12/10の全データ適合は減衰比が上限4に達し、3名の除外検証でゼロ応答を上回らない。12/12には目標COMを対象に微分項、定数＋微分項、バンドパスを比較した[別コード](../../2611/1212_target/identify_target.py)も存在 |
| 12/12計測15試行の視覚加速度→目標COM | $\bar x_b=-\gamma_a a_{visual}$、$H_{v\rightarrow\bar x}=-j2\pi f\gamma_a$。固定PDによる目標COMに対し、$\gamma_a\ge0$（s²）を複素最小二乗。後半3周期、0.1〜0.5 Hz | [72ed7adの結果](../../2611/1212_target/acceleration_fit/summary.csv)。$\gamma_a=0.003981$ s²、試行再抽出の中央95%は0.002887〜0.005297 s²、複素FRF RMSE 3.726 ms。12/19の6試行では0.2 Hzで約0.000562 s²、残差0.770 msで実部が残る。日付・情景・周波数セットが異なるため、係数差の原因は未特定 |

12月19日の8試行は応答評価段階で、これらのモデルの再同定を実行していない。採用済みの最終VRモデルは記録から確認できなかった。タイミング校正、独立した静止対照、定常区間とシグナルの再現性、独立試行での予測性能が残る。単一周波数の反復は同じ周波数での応答のばらつきを確認できるが、一般的な帯域特性の検証には複数周波数が必要。

## 4. MATLAB／Simulinkで開く

```matlab
% リポジトリ直下から
addpath(fullfile(pwd,"matlab_system_id"))
open_system("sonobe2025_figure3")
auditSonobeFigure3
s = loadStudyStimulus("study_sweep90");
% 旧マルチコサインの名前付きCSVフォルダを選択
result = analyzeVisualTrial;
```

- R2025b向けに文書化されている。モデルにSimulink、時間領域同定にSystem Identification Toolbox（`iddata`、`idproc`、`procest`、`compare`、`resid`）が必要。Model Workspaceの既定値とブロック接続を確認し、派生モデルはSLXのコピーへ保存する。 `loadStudyStimulus` は旧 `study_sweep90` の設計JSON、`study_multicosine10` の設計CSVを読み `timeseries` に変換する。設計刺激を支持面入力や実際のQuestログとして扱わない。
- [analyzeVisualTrial.m](../../matlab_system_id/analyzeVisualTrial.m) はSimulinkモデルと独立。既定窓10〜90 s、100 Hz線形補間、学習60%の平均で入出力オフセットを除いて後続40%を検証。P1の符号付きゲイン範囲は−100〜−10⁻⁸、時定数は0.001〜1000 s、遅延は推定しない。100 ms以上の記録断・逆転・無入力等で停止。適合率>50%、ゼロ応答より小さいRMSE、時定数の境界付近を回避した組合せだけを `PROVISIONAL_FIT` とする。
- 別条件では `Window`、`ForceColumn`、`ForceSign`、`MassKg` を確認する。実行すると入力試行フォルダの配下に `*_system_id` を作り、MAT、要約CSV・整列CSV、検証図・残差図を保存する。原データの改変を避ける運用では、入力フォルダを作業用にコピーして実行する。[MATLAB README](../../matlab_system_id/README.md)

## 5. 別系統のモデル

[Kiemel 2リンク](../../2610/kiemel_demo/README.md)、[視覚―姿勢結合シミュレータ](../../2610/posture_coupling_lab/README.md)、[2リンク・年齢パラメータ](../../2610/two_link_lab/age_model_notes.md) はブラウザーで動く独立モデル・可視化。`2610/sonobe_caluculation/` は園部・満武2025の足関節・股関節モード、RMS・RXI・CXI等を扱う別系列。メーカーCSVに含まれるモード加速度 `xix1/xix2/xiy1/xiy2`（mm/s²）を読む入口と、別の再構成・IMU分析用コードがある。支持面モデルの $x_b$ や12月のVR目標COMとは異なる量を扱う。[モード解析README](../../2610/sonobe_caluculation/README.md)
