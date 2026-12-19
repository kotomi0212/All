# リポジトリ構成・履歴・移行環境

[引き継ぎ概要](../../HANDOVER.md) · [実験](experiment.md) · [解析](analysis.md) · [モデル](models.md)

## 構成と資料の優先順

基準コミットではGit追跡4,483ファイル。うち `research_sync/recordings/` が2,447。Gitサブモジュールは見つからなかった。ルートと祖先、リポジトリ内の指示ファイルを探索し、`AGENTS.md`、`CLAUDE.md`、t3code向けの追跡済み設定は見つからなかった。既存の作業指示・データ方針はREADME、操作手順、`.gitignore`、コードに散在する。

| 場所 | 役割・読みどころ |
| --- | --- |
| `research_sync/` | 現行のWindows計測。PythonのGUI・サーバーとC#ヘルパー、QuestのA-Frame/JS、同期・保存、旧刺激、現行・旧テスト。 `vendor/` 内のA-Frameは静的配布用。メーカーDLLは端末側に置く |
| `research_sync/{pilot_profiles,study_profiles}/` | 旧予備刺激の生成CSV／図、sweep・マルチコサイン等の設計データ。現行の予備①・②は `experiment_stimuli.py` の登録が定義元 |
| `research_sync/{recordings,results,analysis_tools}/` | 収録・設定、派生結果と解析ツール。 `results/` は原則ローカルだが、波形の設計物や一部COP図・解析コードなど追跡済み例がある |
| `matlab_system_id/` | 二つのSLX、生成・監査、刺激ロード、時間領域P1同定。 `slprj/`・`*.slxc` は生成キャッシュ |
| `2610/` | 初期FFT（`analyze_fft.py` と集計ワークブック生成）、Kiemel・視覚結合・2リンクWebデモ、[足・股関節モード解析](../../2610/sonobe_caluculation/README.md)。アンダースコアの `sonobe_caluculation/` は解析ソース・Web・出力、ハイフンの `sonobe-caluculation/` は旧AP専用・絶対加速度表示の生成スクリプトと成果物 |
| `2611/261121/` | 11/21のマルチコサインと注視データのコピー、軸・周期・FFT、直接加速度とモデル比較。旧 `sonobe2019.pdf` は `2611/` 直下 |
| `2611/261124/`、`2611/1130/` | 90/100 sの刺激設計、帯域パワー、格子COM、位相・頭部遅延、6本の分割sweepと11/30報告の再解析 |
| `2611/261128/`、`2611/261129/` | COP軌跡、生波形、FFT、スライド帯域FRF、CWTと静止ノイズの比較。分析ごとの `method.json` と図・CSV |
| `2611/261130/` | 独立解析の集積、12/08・12/10の解析も含む。 `plot_grid_ap_com.py`、`plot_reconstructed_target_com.py`、`analyze_1208_com.py` は後続解析が直接読み込む |
| `2611/{1208_arx_armax,1208_com_response,1210_ap_com_identification,1210_sinweep_com,1210_sinweep_raw}/` | ARX／ARMAX比較、各日付の推定COM、掃引の生・LPF波形、実測に基づく試験的な同定とHTML報告 |
| `2611/{1211_seguchi_repeats,1212_target,1215_target,1219_target}/` | 10試行反復、15試行と窓／モデル感度、0.1 Hz・3試行、0.2 Hz・6/8試行。最新コードと結果の入口は[再現手順](analysis.md#実行手順と成果物) |
| `survey/` | 独立した文献調査Webアプリ。サーバーとUI、`data/papers.json` と `evidence.json`、Google Sheets CSVインポート。自動同期なし。[survey README](../../survey/README.md) |
| `test/`、`tmp/`、`2611/tmp/`、`movie/` | トップレベル `test/` は小さな試験ファイル、`tmp/` と日付側 `tmp/` は旧プレビュー・資料等。ローカルの `movie/` には追跡ファイルなし |

ライフサイクルは `control_app → server ↔ quest.js → recording/named_recording → recordings/saved → 日付別解析`。 `ManufacturerCapture → acquisition → raw_decode → recording` が測定データの枝。MATLABの `analyzeVisualTrial` は名前付き収録形式を直接読む。Simulinkの例題は独立する。

実験時の設定は [scene.json](../../research_sync/scene.json)、刺激のPythonプロファイル、`recordings/naming_preferences.json`（次番号等）、試行ごとのメタデータに分かれる。[offline.json](../../research_sync/offline.json) の4 Hz・4次・往復LPFと10〜50 s区間は旧オフライン解析の設定例。[estimation.example.json](../../research_sync/estimation.example.json) の較正・符号・身体値のnullは入力例で、実験の実測パラメータを示さない。

現行操作は [PC計測ソフトの使い方](../../research_sync/PC計測ソフトの使い方.md) を入口にして、[study_stimuli.py](../../research_sync/study_stimuli.py) の `available_conditions()` と照合する。実測値は各試行のメタデータとCSV、旧設計は [PILOT_DESIGN](../../research_sync/PILOT_DESIGN.md) 等を参照する。[ルートREADME](../../README.md) は旧5周期刺激・等速・静止を現在の画面として挙げる。また「実測データをGitに含めない」と記述するが、`10e33e5` で共有方針が変わり、[計測README](../../research_sync/README.md) 内にも新旧の記載が混在する。実際には命名設定、生ログ、記録・派生表と図が追跡される。収録先を指定する場合は、意図する保存場所とGit管理範囲を確認する。

## Gitから確認できる変遷

日付はコミットの著者日。計測日とコミット日が異なる行がある。理由が記録されているものは記載し、その他は変更内容を記した。

| 日付 | コミット | 変化と根拠 |
| --- | --- | --- |
| 10/13〜11/23 | `686d326`、`8db5772`、`82fcdb7`、`19b9e3b` | Kiemelデモ、視覚―姿勢結合・FFT、足／股関節モードと2リンク、関連ブランチをmainへ取り込み |
| 11/22〜11/23 | `8e09a17`、`9576015`、`f46a0d7`、`547e7bd` | Quest／ComBalanceの編集ソース、視覚同定、固定加速度の低周波・少数成分予備、IMU品質警告。低S/Nの可能性から応答を先に確認する方針が計測READMEに残る |
| 11/24 | `b47e745`、`d9ded11`、`a41db60`、`6c6c9cf` | 直接COM加速度への再fit、刺激再設計、MATLABの自動同定とSLX、原著配置と式・接続監査。初期の多周波一次遅れで一致・再現性が弱かった結果を文書化 |
| 11/24〜11/27 | `1534be5`、`392f26a`、`10e33e5`、`3e2173f`、`55dc66c`、`90ba0c8`、`6dd90b8` | 速度一定成分10周波、IMU重力補正の試作、収録Git共有、静止ノイズ・COM位置同定、300秒ダウンsweep、6分割sweep |
| 11/28〜12/04 | `840b3a0`、`5f33b44`、`dff2ac8`、`b43458b`、`f3ef40a` | 5 cm/s条件、CWT、IMU確認、静止とsweepの帯域比較、COM平衡位置の逆推定 |
| 12/07〜12/11 | `8803b3f`、`df6c9bd`、`ba0b18d`、`9234eb4`、`7a1fc1d`、`5ec10c3`、`40592ff`、`c784495` | 等速とSinWEEP、無限点群廊下・Questプレビュー、COP出力、ARX／ARMAX、回転と記録、刺激遷移変更、10試行反復 |
| 12/12〜12/14 | `5c6c988`、`63cdd2f`、`4c1bcb0`、`72ed7ad` | 情景検討、5 cm/sの15試行、目標COM式の比較、視覚加速度モデルの当てはめ |
| 12/15〜12/18 | `1029c15`、`1e43bac`、`de6694c`、`5e0022e`、`f9d8f35`、`b168b43` | 20 cm/s予備正弦波、中央開口20°・壁1.5 mの版、026〜028の記録、壁1 mへ戻して目線に合わせる版、0.1 Hz平均FRF、0.2 Hzを先に15周期へ |
| 12/19 | `d3aa7a4`、`ccdfe2b` | 予備①全周波数15周期、点群室既定、GUI選択を予備条件へ。開始時に目線高を取り直し、正常IMUの誤警告を修正 |
| 12/19 | `4467d54`、`6d462db`、`ffc05de`、`5f06eb9`、`91065eb`、`19cc785` | 0.2 Hzの030〜035を収録し6試行解析、0.1 Hz試行を一度036で保存後029へ改番、0.2 Hzの036・037と通信ログ追加、推定COMで8試行の定常評価 |

旧条件や旧モデルには、GUIで非表示になったもの、別用途の対照、適合や再現性の弱かった候補が含まれる。測定・解析の正式な採用／廃止判断はGitだけから確定できない。観測された変更は、現行GUIを20 cm/sの予備①・②に絞り、最新分析で同定の前に定常性を点検したこと。

### ブランチと状態

ローカル参照で比較した。調査ではfetchせず、リモートの最新状態は確認していない。

| 参照 | 先端 | `main...参照` の左右件数 | 主な系統 |
| --- | --- | --- | --- |
| `main`／`origin/main` | `19cc785` | 0 / 0 | 現行 |
| `feature/kiemel-demo`／`origin/feature/kiemel-demo` | `a1edfbf` | 125 / 0 | デモ、関連計測ソフトの取り込み |
| `origin/feature/quest-combalance-software` | `f46a0d7` | 137 / 0 | 旧低周波予備の取得系 |
| `feature/visual-posture-coupling-simulator` | `8db5772` | 137 / 0 | 姿勢結合・FFT試作 |
| `feature/sweep_high_to_low` | `024c770` | 89 / 0 | 旧掃引設計検討のrevertを含む |
| `feature/survey-app` | `74f9167` | 52 / 0 | 文献サーベイ初版 |
| `feature/test`／`origin/feature/test` | `8ec5f9b` | 140 / 0 | 初期のテスト |

調査開始時に未コミット変更なし。無視対象としてPython仮想環境・キャッシュ、ビルド済みC#、MATLAB生成キャッシュ、ローカル解析結果が存在。Git移行で運ばれる範囲を `git ls-files` と `git check-ignore -v <path>` で確認できる。コミット・pushは今回行っていない。

## 現在の作業状況

| 状態 | 内容 |
| --- | --- |
| 実装・記録済み | 予備2系統の刺激と提示、床反力＋IMU収録、CSV出力、点群室の目線高自動取得、12月19日029〜037のデータ、8本の周期別FRFと定常性の評価。実機環境での再検証は別途必要 |
| 継続中と読める課題 | 同条件の0.2 Hzで定常区間・必要周期数・試行数を評価。静止対照で同期成分と自然動揺を比較し、頭部IMUと推定COMの応答を検討 |
| 未着手または未確認 | 同条件の静止対照と自己運動感の統一記録、最新8試行の後続同定、VR専用SLXの検証、別被験者での再現性。研究全体の進捗管理・最終採用モデルは確認できていない |
| 確認した不具合 | 6試行用 `pilot.py` のglobが8件に拡大し実行に失敗。ルートREADMEの条件・データ共有記述が現行と乖離 |
| 技術的課題 | 表示発光・センサー取得遅延未校正、IMU工学単位と重力分離、プレートの軸・モーメント原点、初期6試行の目線高空欄、S/N・周波数／区間の判断 |

## 開発・解析環境

```powershell
# 利用許可のある All の作業コピー直下
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r research_sync/requirements.txt pandas
# 旧CWTを扱う場合
.\.venv\Scripts\python.exe -m pip install PyWavelets
# PCだけでプレビュー
.\.venv\Scripts\python.exe -m research_sync.visual_preview_server --port 8873
```

- Pythonの計測依存はNumPy ≥2.0、SciPy ≥1.13、Matplotlib ≥3.8、websockets ≥14（[requirements.txt](../../research_sync/requirements.txt)）。Tkinter付きWindows Pythonが必要。pandasは日付別解析に必要だが計測依存一覧に未記載。旧解析の依存は個別に確認する。今回、Python 3.14.4、NumPy 2.5.5、SciPy 1.18.1、pandas 3.1.1、Matplotlib 3.11.2、websockets 17.4 の既存環境でPython再現を確認した。図はMeiryoなどWindowsフォントに依存する場合がある。
- 実機ではQuest／Quest Browser、Meta Quest Developer HubのADB、USBドライバー、ComBalance機器、メーカー制御ソフトと `MedicalFpAmp.dll` が必要。既定パスは `C:\Program Files\Meta Quest Developer Hub\resources\bin\adb.exe` と `C:\Program Files (x86)\テック技販\コムバランス制御ソフトウェア`。C#は64 bit .NET Framework v4.0.30319の `csc.exe` と `System.Web.Extensions.dll` でPC GUIが必要時にビルドする。[build_capture.cmd](../../research_sync/build_capture.cmd) でもビルドできる。メーカーDLLの検査用依存は別の [requirements-inspection.txt](../../research_sync/requirements-inspection.txt)。
- MATLAB／Simulinkは既存の手順がR2025b向け。現端末でR2026bの実行ファイルは確認。ライセンス、Toolbox動作、生成・監査の再実行は未確認。[実行コマンド](models.md#4-matlabsimulinkで開く)
- Node.jsはQuest波形等のテストと、独立した文献アプリ・デモで使う。文献アプリはNode 22以降で `survey/` から `node server.mjs`、既定はローカル4173。ブラウザ側のA-Frame 1.7.0はリポジトリ同梱。外部参照PDF、旧メーカー計測CSV、ローカル生成結果はパスやGit収録の有無を個別に確認する。たとえばSimulinkガイドが挙げる `園部2025.pdf` と旧モード解析READMEの `Test_00010.csv` は追跡一覧に同名の原本がない。

リポジトリ直下で実機なしの既存チェックを選んで実行できる。

```powershell
.\.venv\Scripts\python.exe -m unittest research_sync.test_low_band research_sync.test_visual_stimulus research_sync.test_control research_sync.test_fixation_sync research_sync.test_named_recording
node research_sync/test_quest.js
node research_sync/test_fixation_target.js
```

## エージェント作業時の実務

- 刺激を変更するときはPythonの登録・検証とJSの生成式、ブラウザ再読み込み、保存名・メタデータとの互換性をそろえる。設計CSVとQuestが実際に適用したログを照合し、旧試行を再解釈する際は収録時の設定を使う。
- 解析は入力ファイル、試行番号、情景、単位、符号、時計列、基線と窓、フィルタ、出力変数、平均の順序を記録する。複数条件を比較するとき、変更した条件が収録変更か、処理変更か、研究仮説の変更かを記録する。
- 共通の言語規約ファイルは見つからなかった。既存の入口、日付別スクリプトの相対パス、メーカー入力CSVの互換性、TkinterとQuestのWebXRを使う現構成を前提に局所的に変更する。記録形式を変える作業は旧CSVと新CSVの双方で確認する。
- 試行フォルダと生ログは元のまま参照し、派生結果は新規フォルダへ出す。取得前の装置設定や命名番号は別PCの記録から機械的にコピーせず、実験セッションで確認する。個人の記録・トークン・ローカル機器情報をエージェント間の共有時に貼り付けない。
