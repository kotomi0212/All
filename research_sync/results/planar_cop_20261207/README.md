# 2026年12月7日の等速視覚刺激と床面COP

6名の完了29試行を、5・10・50・100・500 cm/sの条件で整理した。瀬口の5 cm/sは欠測。全時間軌跡の個別図には、瀬口の1 cm/s中断試行（約54.6秒）を参考図として収録した。

| 図 | 一覧 | 個別図 |
| --- | --- | --- |
| 全時間のCOP軌跡。色は経過秒数 | [PNG](planar_cop_20261207_overview.png) | [ZIP](planar_cop_20261207_individual.zip) |
| 定常後半25秒のCOP軌跡。前進11–36秒を赤、後進63–88秒を青で表示 | [PNG](planar_cop_20261207_steady25_overview.png) | [ZIP](planar_cop_20261207_steady25_individual.zip) |
| 刺激速度と前後COP変位の時刻歴 | [PNG](planar_cop_20261207_timeseries_overview.png) | [ZIP](planar_cop_20261207_timeseries_individual.zip) |
| 前後COP速度を加えた時刻歴 | [PNG](planar_cop_20261207_timeseries_with_velocity_overview.png) | [ZIP](planar_cop_20261207_timeseries_with_velocity_individual.zip) |
| 前後COPに5 Hzローパスを適用した時刻歴 | [PNG](planar_cop_20261207_timeseries_lowpass_5hz_overview.png) | [ZIP](planar_cop_20261207_timeseries_lowpass_5hz_individual.zip) |

## 無刺激時を基準にした前後COP平衡位置

[試行別CSV](ap_equilibrium.csv)と[速度条件別の図](ap_equilibrium.png)に、完了29試行の結果を収録した。既存の5 Hzローパス処理を適用した前後COPについて、刺激停止の10秒後にあたる47–57秒を前進・後進共通の基準とした。前進11–36秒と後進63–88秒の平均から、この基準区間の平均を引いた。各区間は開始時刻を含み、終了時刻を含まない。COPの符号は既存の前後COP図と同じ。

基準区間内の変化を確認できるよう、CSVには無刺激区間の後半5秒と前半5秒の平均差（後半−前半、mm）も記載した。

### ローパスなしの20秒平均

[試行別CSV](ap_equilibrium_raw_20s.csv)と[刺激速度を対数軸にした図](ap_equilibrium_raw_20s_log_speed.png)では、ローパスを適用せず、前進16–36秒・後進68–88秒の平均COPから47–57秒の平均COPを引いた。図では同じ被験者の点を線で結び、黒の破線で条件平均を示した。

### 刺激速度と床面COPの同期動画

[29試行のMP4一式](cop_stimulus_videos_29.zip)は、実験時刻0–94秒を2倍速で再生する。左パネルでは横軸を記録された刺激速度、縦軸を経過時間とし、赤で経過を示す。右パネルではローパスなしの左右・前後COPから47–57秒の平均位置を引き、全試行で共通の軸範囲を使用する。両パネルの赤点は同じ時刻を示す。

## 再生成

PythonにNumPy、pandas、Matplotlib、Pillow、SciPyを用意し、リポジトリのルートから対象のスクリプトを実行する。出力先は各スクリプトと同じフォルダー。

```powershell
python research_sync/results/planar_cop_20261207/plot_planar_cop.py research_sync/recordings
python research_sync/results/planar_cop_20261207/plot_planar_cop_steady25.py research_sync/recordings
python research_sync/results/planar_cop_20261207/plot_planar_cop_timeseries.py research_sync/recordings
python research_sync/results/planar_cop_20261207/plot_planar_cop_timeseries_with_velocity.py research_sync/recordings
python research_sync/results/planar_cop_20261207/plot_planar_cop_timeseries_lowpass_5hz.py research_sync/recordings
python research_sync/results/planar_cop_20261207/calculate_ap_equilibrium.py research_sync/recordings
python research_sync/results/planar_cop_20261207/render_cop_stimulus_videos.py research_sync/recordings
```

動画の生成にはWindowsのMedia Foundationを使う。

5 Hz版は前後COPに4次Butterworthローパスを往復適用し、平滑化後の変位を時間微分して速度を求めた。各ZIPのREADMEに個別図と元データの対応を掲載した。
