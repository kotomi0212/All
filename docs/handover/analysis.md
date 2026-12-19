# データ解析と再現

[引き継ぎ概要](../../HANDOVER.md) · [収録仕様](experiment.md) · [モデル](models.md) · [履歴・環境](repository.md)

## 生データからFRFまで

1. 名前付き試行の `*_metadata.json`、`*_quest.csv`、`*_combalance.csv` を読む。読み込みは [1211/analyze.py](../../2611/1211_seguchi_repeats/analyze.py) の `load` → [plot_grid_ap_com.py](../../2611/261130/plot_grid_ap_com.py) の `read_signals`。最新解析でもこの日付フォルダをまたぐ依存関係を使う。`load` は終了が `complete` であることと対象被験者を明示的に検査する。別被験者への再利用時は条件を確認する。
2. Questの `pc_mapped_time_s` と `stimulus_elapsed_s` の線形関係を推定し、床反力の `pc_estimated_sample_time_s` を刺激開始基準の秒に変換する。床反力とQuestの時刻単調増加、重要列の有限性を確認。8試行版は点群室、試行番号、0.2 Hz、区間 [0,75] s、記録範囲、連続サンプル番号、Quest／COM／PC受信間隔が50 ms以下であることを検査する。
3. プレートから推定するAP COM（m）はコードで $x_b=(M_x-cF_y)/(m_b g)$、$c=-\mathrm{FpAz0}+J_b/(m_b l_b)+0.039H+l_b$、$m_b=0.978M$、$l_b=0.513H$、$J_b=0.0473MH^2$、$g=9.80665$ m/s²。$H$ は身長m、$M$ はメタデータの推定質量kg。$c$ はmとして働く。直接のAP COM加速度は $F_y/M$（m/s²）。COPでは別式の $+M_x/F_z$ を使う旧手順がある。身体位置、プレート方向、力とモーメントの符号・原点は各データの配置と照合する。[元のtrial_signals.py](../../2611/261124/trial_signals.py) · [AP符号の調査記録](../../research_sync/analysis_tools/README.md)
4. 最新の8試行では各試行のQuest速度と推定COM変位を0〜75 s未満の100 Hz共通軸に線形補間してから、それぞれ時刻ごとの算術平均を取る。Quest最初のフレームより前は速度0。推定COMにLPFや刺激前基線差引きは適用していない。図で平均波形から全区間平均を引き、周期ごとの回帰に定数・直線を入れる。出力 `mean_com_m` は図の平均差引き前。
5. 0.2 Hzの各5 sを定数・直線・正弦・余弦で最小二乗回帰。複素係数を入力 $U$、出力 $Y$ とすると、一周期は $Y/U$、複数周期は $\sum YU^*/\sum |U|^2$（H1型）。この入出力（m/s→m）のゲイン単位はs、CSVの `gain_ms` はその1000倍で、時間遅れを示す値ではない。位相の表示枝は−180°付近を連続に見せる。試行を先に時系列平均する手法、試行の複素係数をプールする手法、FFT振幅を平均する手法は異なる量を返す。[pilot1_cycles.py](../../2611/1219_target/pilot1_cycles.py) · [pilot.py](../../2611/1219_target/pilot.py) · [調和回帰 fit](../../2611/261130/analyze_1208_com.py)

### 原点・フィルタは解析ごとに確認

| 経路 | オフセット・フィルタ・入力と出力 |
| --- | --- |
| 12/19の8試行 | 上記の推定COMと視覚速度。COMを図示するときの平均差引き、回帰内の周期別定数・傾向。LPFなし |
| 12/15の3試行、12/19の先行6試行 | 全体の前後約8 sも100 Hzに載せて目標COMをオフライン逆推定。COM平滑は6次Butterworth 0.70 Hzの往復、微分は9点・6次Savitzky–Golay、遅延項では0.155 s先を補間。窓内を切り出して回帰 |
| 12/11の反復／12/12の目標COM | 12/11の推定COMの比較用基線は−8〜−1 s、感度比較は−3〜−1 s。目標COMや12/12の加速度モデル当てはめでは−8〜−1 sの平均を引く。各定周波数の後半3周期を使う版がある |
| 旧格子sweep・同条件静止との比較 | 身体・室・情景を合わせた静止基線、同日があれば優先。表示用COM速度の計算前に4次Butterworth 3 Hzの往復。静止がなければ同条件基線の扱いを確認。低周波の平均位置差をみる比較では区間平均除去・HPFの有無を区別 |
| 旧COM・頭部応答 | `2611/1210_sinweep_raw/` は生値およびCOM／頭部1 Hz LPF比較の成果物。CWTにはCOM速度0.02 Hz HPF版と静止立位パワー比版がある。外部IMUの重力補正試作は静止2 s、IMU姿勢推定・反射拡張積分、0.05 Hz未満を除外、1 Hz往復LPF。校正・傾斜分離は暫定 |

根拠は [目標COM逆推定](../../2611/261130/plot_reconstructed_target_com.py)、[12/11・目標COM](../../2611/1211_seguchi_repeats/analyze_target_com.py)、[12/12モデル当てはめ](../../2611/1212_target/fit_acceleration.py)、[旧解析ツール](../../research_sync/analysis_tools/README.md)。収録のVR床原点、プレートの物理原点・校正、解析の基線差引きは別の操作。

## 12月19日の記録・結果

| 試行 | 条件と確認事項 |
| --- | --- |
| 029 | 0.1 Hz・15周期・150 s。旧番号036から改番（`5f06eb9`）。最新0.2 Hz解析の対象外 |
| 030〜035 | 0.2 Hz・15周期・75 s。名前付き保存メタデータの目線高は空欄。先行6試行の対象 |
| 036〜037 | 同じ0.2 Hz条件で追加。目線高は約1.400 m、1.395 m。030〜037で最新の8試行 |

8試行版は開始候補を第1〜13周期とし、各候補から第15周期までの複素H1を参照に、その末尾区間の各周期がゲイン±20%・位相±15%に全て収まるか調べる。候補は0件で、定常周期から復元抽出する `bootstrap.csv` と `bootstrap.png` は生成されなかった。第2〜4周期は4.34〜5.31 ms、−157〜−153°。第7周期は2.80 ms、約−85°。後半にもばらつきがある。[判定表](../../2611/1219_target/pilot1_8trials/settling.csv) · [周期別結果](../../2611/1219_target/pilot1_8trials/cycle_frf.csv)

6試行の全75 s調和回帰では視覚速度基準で、外部IMUのチャンネル2は6.10 count・−1.2°、推定COMは0.445 mm・−172.0°、目標COMは0.182 mm・−50.9°（いずれも複素平均の振幅）。IMUの「Z」はこの旧解析の代表チャンネル名で、重力分離・単位換算はしていない。FFTは直線傾向除去、矩形窓、片側振幅、分解能1/75 Hz。近傍比は両側各6ビンの振幅中央値を参照し、静止対照由来のS/Nとは区別する。位相集中度 $R$ は単位位相ベクトル平均の長さ。単一被験者の反復で、探索的な `p_uniform` は多重比較未補正。

同じ6試行の平均波形から推定した**目標COM**の周期別H1は累積5、10、15周期で1.690、1.112、1.045 ms。全15周期の位相−42.5°、連続2周期のブロック抽出で複素FRF距離の95パーセンタイルが0.484 ms。先頭5周期を外すと0.726 ms。これは既存の平均波形内での周期再抽出で、参加者間・試行間の信頼区間とは意味が異なる。`trial_count.py` は逆に15周期を固定し、試行の組合せ・経験分布の復元抽出で振幅を見る。比較対照、自己運動感、試行間再現性の課題は[元報告](../../2611/1219_target/README.md)を参照する。

## 実行手順と成果物

リポジトリ直下のPowerShellで実行する。環境構築は[開発環境](repository.md#開発解析環境)。

```powershell
$out = Join-Path ([System.IO.Path]::GetTempPath()) ("all-b4-" + [guid]::NewGuid())
$env:PYTHONDONTWRITEBYTECODE = "1"
.\.venv\Scripts\python.exe 2611/1219_target/pilot1_cycles.py --output (Join-Path $out "1219-8")
.\.venv\Scripts\python.exe 2611/1215_target/analyze.py --output (Join-Path $out "1215-3")
```

| 入口 | 既定出力／今回の確認 |
| --- | --- |
| `2611/1219_target/pilot1_cycles.py` | `pilot1_8trials/` の `mean_waveform.csv`、`cycle_frf.csv`、`settling.csv`、`quality.csv`、`cycles.png`。別ディレクトリで再実行し、4 CSVのSHA-256が追跡済みの成果物と一致。PNGの照合は未実施 |
| `2611/1215_target/analyze.py` | 0.1 Hz・10周期、026〜028。既定はローカル `research_sync/results/1215_0p1Hz_mean_waveform/`。今回、別出力先でCSV 5件と図1件の生成を確認 |
| `2611/1219_target/pilot.py` | 6試行の周期別・窓別・ブートストラップ・感度を `results/` に生成。`--output` 対応。**現行 `main` では失敗を再現**。全0.2 Hzフォルダを拾うglobが8件、`TRIALS` が6件で、`zip(strict=True)` が `ValueError: zip() argument 2 is longer than argument 1`。歴史的な入力セットは `6d462db`（030〜035）のスナップショット。修正する場合は試行番号で絞り、件数とメタデータ照合を維持する |
| `2611/1219_target/spectrum.py` → `trial_count.py` | 前者は番号を指定して030〜035のCSVからFFT・位相・区間表、後者は `results/by_trial.csv` から試行数別集計。共に `results/` に書く。追跡済み結果を保存したまま実行するには、一時チェックアウト等に隔離する。今回この2本はコードと既存出力を確認 |
| `2611/1211_seguchi_repeats/analyze.py`、`analyze_target_com.py`、`bootstrap_10.py` | 旧10試行（001〜010）の波形・FRF・静止比較・試行数感度。日付フォルダ直下と `target_com_last3/` に出力 |
| `2611/1212_target/fit_acceleration.py` | 旧15試行（011〜025）、後半3周期、目標COMの視覚加速度モデル。`bode.csv` と照合し `acceleration_fit/` に表と図を生成 |

その他の共通ツールは [analysis_tools/README](../../research_sync/analysis_tools/README.md)。`analyze_periodic_response.py`（周期応答）、`static_noise_analysis.py`（静止ノイズ）、`fit_visual_path.py`（条件付き同定）、`identify_com_position.py`（COM位置）、`correct_head_gravity.py`（頭部重力補正試作）。`research_sync/解析ソフトを起動.cmd` が開く `app.py` は旧メーカーCSVのオフラインGUIで、12月19日解析の入口は上記の日付別CLI。
