"""個人ごとのCOP: 頭部固定 > 空間固定 となる連続した周波数帯(クラスタ)の検定。
入力: ペア(頭部固定試行, 空間固定試行)のリスト。各ペアで周波数ビン(0.05 Hz刻み, 20 sセグメントWelch, 0.04 Hz HP)のログパワー比を出し、
ビンごとのt統計量(ペア間, 片側) > 閾値 の連続区間をクラスタとし、クラスタ質量(t値の和)を符号反転置換(2^nペア)で検定。
周波数方向の多重比較は「最大クラスタ質量」で制御されるので、帯域を10本から探してもFWERが保たれる。
使い方: py -3 cop_band_cluster_test.py   (ここでは動作確認として mura/takato の既存4ペアを使用)"""
import sys, itertools
from pathlib import Path
import numpy as np
from scipy import stats
from scipy.signal import welch, butter, sosfiltfilt
HERE = Path(__file__).resolve().parent
FS = 100.0; NPS = 2000; FMAX = 0.5
HP = butter(4, 0.04, "highpass", fs=FS, output="sos")
def log_psd(x):
    f, p = welch(sosfiltfilt(HP, x), FS, window="hann", nperseg=NPS, noverlap=0, detrend="linear"); m = (f > 0) & (f <= FMAX + 1e-9); return f[m], np.log(p[m])
def pair_logratio(x_head, x_world):
    f, a = log_psd(x_head); _, b = log_psd(x_world); return f, a - b
def clusters(t, thr):
    out, i = [], 0
    while i < len(t):
        if t[i] > thr:
            j = i
            while j + 1 < len(t) and t[j + 1] > thr: j += 1
            out.append((i, j, t[i:j + 1].sum())); i = j + 1
        else: i += 1
    return out
def tstat(L):
    n = L.shape[0]; return L.mean(0) / (L.std(0, ddof=1) / np.sqrt(n) + 1e-12)
def cluster_test(L, alpha_form=.05):
    """L: (ペア数, 周波数ビン数) のログパワー比。返値: クラスタ一覧[(f_lo_idx, f_hi_idx, 質量, p)], 閾値"""
    n = L.shape[0]; thr = stats.t.ppf(1 - alpha_form, n - 1); obs = clusters(tstat(L), thr)
    null = []
    for sg in itertools.product((1, -1), repeat=n):
        c = clusters(tstat(L * np.array(sg)[:, None]), thr); null.append(max([m for _, _, m in c], default=0))
    null = np.array(null)
    return [(i, j, m, float((null >= m).mean())) for i, j, m in obs], thr
def report(f, L, label):
    res, thr = cluster_test(L); print(f"[{label}] ペア数 {L.shape[0]}, クラスタ形成閾値 t>{thr:.2f}, 符号反転置換 {2 ** L.shape[0]} 通り(最小p={1 / 2 ** L.shape[0]:.3f})")
    if not res: print("  クラスタなし(どのビンも閾値を超えない)")
    for i, j, m, p in res: print(f"  {f[i]:.2f}〜{f[j]:.2f} Hz  質量 {m:.1f}  p={p:.3f}  平均比 {np.exp(L[:, i:j + 1].mean()):.2f}倍")
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent / "1228"))
    import plot_ito_mura_cop_overlay as C
    import plot_ito_mura_head_acc_overlay as A
    L = []
    for s in ("mura29", "takato"):
        for k in range(2):
            f, lr = pair_logratio(C.load(s, *A.CASES[2][1][s][k]), C.load(s, *A.CASES[3][1][s][k])); L.append(lr)
    report(f, np.array(L), "動作確認: mura/takato 既存4ペア(個人別ではない)")
