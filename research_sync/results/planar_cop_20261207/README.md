# 2026年12月7日の等速視覚刺激と床面COP

6名の完了29試行を、5・10・50・100・500 cm/sの条件で整理した。瀬口の5 cm/sは欠測。全時間軌跡の個別図には、瀬口の1 cm/s中断試行（約54.6秒）を参考図として収録した。

| 図 | 一覧 | 個別図 |
| --- | --- | --- |
| 全時間のCOP軌跡。色は経過秒数 | [PNG](planar_cop_20261207_overview.png) | [ZIP](planar_cop_20261207_individual.zip) |
| 定常後半25秒のCOP軌跡。前進11–36秒を赤、後進63–88秒を青で表示 | [PNG](planar_cop_20261207_steady25_overview.png) | [ZIP](planar_cop_20261207_steady25_individual.zip) |
| 刺激速度と前後COP変位の時刻歴 | [PNG](planar_cop_20261207_timeseries_overview.png) | [ZIP](planar_cop_20261207_timeseries_individual.zip) |
| 前後COP速度を加えた時刻歴 | [PNG](planar_cop_20261207_timeseries_with_velocity_overview.png) | [ZIP](planar_cop_20261207_timeseries_with_velocity_individual.zip) |
| 前後COPに5 Hzローパスを適用した時刻歴 | [PNG](planar_cop_20261207_timeseries_lowpass_5hz_overview.png) | [ZIP](planar_cop_20261207_timeseries_lowpass_5hz_individual.zip) |

## 再生成

PythonにNumPy、pandas、Matplotlib、Pillow、SciPyを用意し、リポジトリのルートから対象のスクリプトを実行する。出力先は各スクリプトと同じフォルダー。

```powershell
python research_sync/results/planar_cop_20261207/plot_planar_cop.py research_sync/recordings
python research_sync/results/planar_cop_20261207/plot_planar_cop_steady25.py research_sync/recordings
python research_sync/results/planar_cop_20261207/plot_planar_cop_timeseries.py research_sync/recordings
python research_sync/results/planar_cop_20261207/plot_planar_cop_timeseries_with_velocity.py research_sync/recordings
python research_sync/results/planar_cop_20261207/plot_planar_cop_timeseries_lowpass_5hz.py research_sync/recordings
```

5 Hz版は前後COPに4次Butterworthローパスを往復適用し、平滑化後の変位を時間微分して速度を求めた。各ZIPのREADMEに個別図と元データの対応を掲載した。
