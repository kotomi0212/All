# 実験・収録システム

[引き継ぎ概要](../../HANDOVER.md) · [解析](analysis.md) · [モデル](models.md) · [履歴・環境](repository.md)

## 1. 現行の刺激と情景

| PC画面の選択肢 | 周波数と周期 | 刺激時間 | 刺激後 |
| --- | --- | --- | --- |
| 予備① 単一正弦波 | 0.1、0.2、0.3、0.4、0.5 Hzから1つ、15周期 | 順に150、75、50、37.5、30 s | 終了位置で10 s記録 |
| 予備② 0.2↔0.4 Hz 2周波スイープ UP／DOWN | 0.2→0.4 Hz（UP）／0.4→0.2 Hz（DOWN）、各5周期、遷移は平均周波数の1周期分（3.33 s） | 約40.83 s | 終了位置で10 s記録して開始位置へ戻す |

双方ともAP速度の片振幅は0.20 m/s（p-p 0.40 m/s）、旧注視課題の設定を使わない（`fixation=None`）。`frequency_blocks[].analysis_interval_s` は刺激開始基準の定周波数区間で、定常応答が確認済みという意味は持たない。切替区間は `transition_intervals_s`。条件名・保存名互換は [experiment_stimuli.py](../../research_sync/experiment_stimuli.py)、生成は [waveform.js](../../research_sync/waveform.js) の `evaluateVelocitySine`。

定周波数区間で角周波数 $\omega=2\pi f$、区間開始値を $x_0,\phi_0$ とし、$v=0.20\sin(\phi_0+\omega t)$、$x=x_0+(0.20/\omega)\{\cos\phi_0-\cos(\phi_0+\omega t)\}$、$a=0.20\omega\cos(\phi_0+\omega t)$。開始位相は0 rad、開始位置は0 m。以下の変位は振動中心からの片振幅。単一条件では初期位置からの変位範囲が0〜その2倍になる。開始・終了外では速度と加速度を0にするため、端の加速度を滑らかにランプで包む設計ではない。段階条件の遷移中は瞬時周波数を半コサイン補間し、積分した位相で速度を計算し、その速度を16点Gauss–Legendre求積で積分して位置を継ぐ。

| f (Hz) | 変位片振幅 (m) | 加速度片振幅 (m/s²) |
| ---: | ---: | ---: |
| 0.1 | 0.3183 | 0.1257 |
| 0.2 | 0.1592 | 0.2513 |
| 0.3 | 0.1061 | 0.3770 |
| 0.4 | 0.0796 | 0.5027 |
| 0.5 | 0.0637 | 0.6283 |

点群室の寸法は幅6 m・高さ3 m・奥行き7 m。正面壁は基準位置の1 m前、左右壁は各3 m、背面壁は6 m後ろ。壁と天井に固定シード28719で400点/m²、点の直径は7 mm。壁と天井は刺激に従い前後に動き、無地の床は静止する。目線高の水平正面を中心とする直径20°の点なし領域を基準位置で定め、試行中の頭部運動には追従させない。Questの正面は−Z。背景モードとして標準格子、近接格子、電車、無限点群廊下も実装される。標準格子は6×6 m、高さ3 m、前壁3 m、格子50 cm。廊下は幅4 m、高さ3 m、点の減衰8〜20 m。実際の記録条件は個々のメタデータの `scene` と `stimulus.scene` を優先する。[scene.json](../../research_sync/scene.json) · [点群室](../../research_sync/dot-room-scene.js) · [Quest実装](../../research_sync/quest.js) · [操作手順](../../research_sync/PC計測ソフトの使い方.md)

## 2. ソフトの経路と実機手順

1. WindowsにMeta Quest Developer Hub（ADB）、メーカーのComBalance制御ソフトとUSBドライバーを準備し、Quest USBデバッグを許可する。機器を接続し、メーカーソフトを閉じてから [計測ランチャー](../../research_sync/計測ソフトを起動.cmd) を起動する。
2. PCの「USB接続・準備」を押す。`control_app.py` がADB reverseでHTTP 8443／WebSocket 8765を転送し、`server.py` と必要なC#取得ヘルパーを準備する。Quest Browserの `http://localhost:8443` で初回は標準VRボタンを押す。コード更新後はPCアプリ再起動とQuestの再読み込みを行う（検査するクライアント版は `pc-control-v13`）。
3. 情景、刺激、次の試行番号、身長、被験者欄を確認する。頭部IMUの信号確認はPC GUIで実施できる。確認用生データはセッションの `imu_checks/` に残る。記録用の立位方向、機器原点、被験者の位置をそろえる。
4. 待ち時間（既定10 s、3〜30 s）を指定して予約する。床反力取得を開始し、外部IMUの受信確認を最大1.5 s待ってからカウントダウンする。点群室ではQuestが開始時に床基準の目線高を毎回取得し、取得できない場合は刺激を開始しない。期限超過・XR描画停止・切断時は中止し、旧予約の再生はしない。
5. 自然終了またはPCの「停止」を待つ。セッション内のCSVと生ログを保持し、終了時にメーカー設定を復元する。名前付き保存確認で「はい」のときに `saved/` に確定し、成功後だけ次番号を増やす。「いいえ」でもセッションの復旧用データは残る。同名には上書きしない。強制終了は設定復元を妨げる。

機器なしのPC単眼プレビューは `python -m research_sync.visual_preview_server --port 8873` で `http://localhost:8873/pilot-preview.html`。QuestのみならGUIの「VR映像確認（床反力計なし）」を使う。この場合は `visual-preview/` に映像ログを保存する。過去の回転廊下のプレビューモードは専用CMDも存在する。[control_app.py](../../research_sync/control_app.py) · [server.py](../../research_sync/server.py) · [メーカー取得](../../research_sync/ManufacturerCapture.cs) · [CSV保存手順](../../research_sync/CSV保存の使い方.md)

## 3. 時計・サンプリング

- **Quest** は予定PC時刻をローカル時計に変換して、フレームごとにローカルで波形を評価する。4時刻プローブはQuest送信／PC受信／PC送信／Quest受信。書き出しの `fit_clock` は最低8件、選択点の時刻幅1 s以上を要求し、時間四分位ごとに低RTT側半分を選んで中点にアフィン回帰する。Questログは不等間隔の描画処理ログ。12月19日030〜037の最大フレーム間隔は25.9 ms。ディスプレイの実発光は未計測。
- **ComBalance・頭部IMU** はメーカーAPIの同じ受信ブロックから取得する。`Frequency` は装置メタデータから読む。12月19日029〜037のCSVはすべて公称100 Hz、取得側の既定バッチは2サンプル。受信前後のPC単調時刻を保存し、`recording.py` が受信下包絡のアフィン回帰から暫定サンプル時刻を割り当てる。PC時刻はWindows QPC／`perf_counter` 基準。センサーの内部取得時刻・絶対遅延は未校正。
- **解析** の100 Hz共通格子は独立の解析設定で、上記の取得・描画レートと区別する。Clock probeのRTT、受信間隔、表示処理と発光、センサー取得と受信はそれぞれ異なる指標。位相の物理解釈には未校正遅延が残る。[clocks.py](../../research_sync/clocks.py) · [recording.py](../../research_sync/recording.py) · [取得設定](../../research_sync/acquisition.py)

## 4. 保存物と列

既定の親は `research_sync/recordings/`。起動・接続ごとの `session-*/events.jsonl`（一部はgzip）に通信・操作イベントがあり、`trials/<試行ID>/` に一次CSVと `combalance_raw/` がある。名前付き保存は `saved/<試行日_被験者_条件_番号>/<同じ名前>_*.csv`。試行日は開始予約の日本時間から求める。解析が名前付きデータを読む場合は、フォルダと各ファイル接頭辞を一致させる。メタデータ内の旧PC絶対パスは記録上の情報として保持する。

| ファイル | 主な変数・意味 |
| --- | --- |
| `quest.csv` | `quest_time_s`、`pc_mapped_time_s`、`stimulus_elapsed_s`（すべてs）、`ap_displacement_m`（m）、`ap_velocity_m_s`（m/s）、`ap_acceleration_m_s2`（m/s²）、`application_state`、注視座標（m）。回転の旧条件では角度・角速度列も追加 |
| `combalance.csv` | `sample_index`、`sample_elapsed_s`、`sampling_hz`、`pc_before_block_read_s`、`pc_after_block_read_s`、`pc_estimated_sample_time_s`、`pc_acquisition_time_s`（未検証のため空欄）、`timestamp_quality=receipt_fit_unvalidated` |
| 同床反力・IMU列 | `sensor_Fx_N`〜`sensor_Fz_N`（N）、`sensor_Mx_Nm`〜`sensor_Mz_Nm`（N·m）、`force_adc_0…11`、`onboard_imu_count_0…6`、`external_imu_count_0…6`（生count） |
| `clock_probes.csv` | `quest_send_s`、`pc_receive_s`、`pc_send_s`、`quest_receive_s` |
| `metadata.json` | `trial_id`、終了理由、`stimulus`（波形・区間・情景・`eye_height_m`・`post_recording_s`）、参加者、体重推定、時計対応、`device_parameters`、`external_imu_quality` |
| `combalance_raw/` | `raw_blocks.jsonl`（Base64の受信バイトと時刻）、`device_parameters.json`（周波数・バッチ・校正値等）、`helper_shutdown.txt`（停止・復元） |

6軸は装置座標のままメーカー係数で工学単位に変換される。CSV保存段階では姿勢軸への変換、フィルタ、COM、FRFを行わない。名前付きCSVでは `subject`、`height_cm`、`body_mass_kg`、`body_mass_status`、`trial_number`、`visual_condition` を保存する。質量推定は刺激前最後2 sの鉛直Fz中央値の絶対値を9.80665 m/s²で割る。20点以上、時刻幅0.5 s以上、推定10〜250 kg、変動RMSが中央値絶対値の5%以下を要求し、無効値は空欄。着用品とゼロ点誤差も含み得る。外部7chの信号受信警告は軸・単位・重力分離の検証を含まない。[raw_decode.py](../../research_sync/raw_decode.py) · [named_recording.py](../../research_sync/named_recording.py) · [imu_quality.py](../../research_sync/imu_quality.py)

## 5. 旧プロファイルの扱い

旧±5／±10 cm/s段階正弦波（各5周期、両端3 s、ゼロ交差切替）、等速前後並進（5／10／50／100／500 cm/s、104 s、中央静止30 s）、静止100 s、注視30 s、30成分90 sマルチコサイン、10成分や5成分の刺激、90／100／200／300 s系のsweep、回転条件が履歴・コード・データに存在する。旧波形と保存名は既存データの読み出しに必要。旧低周波予備の工学的上限や解析区間は、20 cm/sの現行条件へ流用できない。詳細な定義元は [experiment_stimuli.py](../../research_sync/experiment_stimuli.py)、[study_stimuli.py](../../research_sync/study_stimuli.py)、[low_band.py](../../research_sync/low_band.py)、[band_sweeps.py](../../research_sync/band_sweeps.py)、[trial_stimuli.py](../../research_sync/trial_stimuli.py)、[PILOT_DESIGN.md](../../research_sync/PILOT_DESIGN.md)、[VISUAL_STIMULUS.md](../../research_sync/VISUAL_STIMULUS.md)。
