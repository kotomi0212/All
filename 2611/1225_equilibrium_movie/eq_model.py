"""視覚速度 u → 平衡点 z=H(s)u → 体(倒立振子) G(s) → 重心角度 θ = G z + n  のモデル(動画3,4・理論図で共有)。
 H(s) = K e^{-s Td} / (τ s + 1)   視覚→平衡点(ゲイン・遅れ。周波数で ゲイン/位相が変わる)
 G(s) = wn^2 / (s^2 + 2ζ wn s + wn^2)   平衡点→重心角度(制御された倒立振子)
 n(t)  揺れのノイズ(出力側に加算するランダム揺動、u,z とは独立)
 観測できるのは θ(重心動揺)だけ:  θ = G·H·u + n
"""
import numpy as np
from scipy import signal

DT = 0.002
L = 1.0
VB = 1.0
K = np.deg2rad(11.5) / VB       # rad / (m/s)  定常ゲイン(1 m/sで11.5°)
TAU, TD = 1.2, 0.2              # 時定数[s], むだ時間[s]
WN_A, ZETA_A = 2 * np.pi * 0.6, 0.35   # 世界A: 体の動特性
TAU_X = 0.5                            # 世界B: 体が G_A/(TAU_X s+1)(さらに遅い体)
T1, T2, T3, T_END, RAMP = 6.0, 16.0, 36.0, 46.0, 0.6
F1, F2 = 0.1, 0.4


def time_axis():
    return np.arange(0, T_END, DT)


def stimulus(t):
    s = np.clip((t - T1) / RAMP, 0, 1); s = s * s * (3 - 2 * s)
    u = VB * s
    u = np.where(t >= T2, VB * np.cos(2 * np.pi * F1 * (t - T2)), u)
    u = np.where(t >= T3, VB * np.cos(2 * np.pi * F2 * (t - T3)), u)
    return u


def H_freq(f, tau=TAU, td=TD):
    w = 2 * np.pi * np.asarray(f)
    return K * np.exp(-1j * w * td) / (1 + 1j * w * tau)


def G_freq(f, wn, zeta):
    s = 2j * np.pi * np.asarray(f)
    return wn**2 / (s**2 + 2 * zeta * wn * s + wn**2)


def GB_freq(f):
    return G_freq(f, WN_A, ZETA_A) / (1 + 2j * np.pi * np.asarray(f) * TAU_X)


def F_freq(f):
    """世界B: G_B = G_A/F, H_B = F·H_A, F = 1 + TAU_X s"""
    return 1 + 2j * np.pi * np.asarray(f) * TAU_X


def _lsim(num, den, x, t):
    return signal.lsim(signal.TransferFunction(num, den), x, t)[1]


def simulate():
    t = time_axis(); u = stimulus(t)
    nd = int(round(TD / DT)); ud = np.r_[np.zeros(nd), u[:len(u) - nd]]
    zA = _lsim([K], [TAU, 1], ud, t)                                        # 世界Aの平衡点
    thA_det = _lsim([WN_A**2], [1, 2 * ZETA_A * WN_A, WN_A**2], zA, t)      # G_A z_A
    # 世界B: G_B = G_A/(1+TAU_X s), z_B = (1+TAU_X s) z_A  → G_B z_B = G_A z_A
    zB = zA + TAU_X * np.gradient(zA, DT)
    thB_det = _lsim([WN_A**2], np.convolve([1, 2 * ZETA_A * WN_A, WN_A**2], [TAU_X, 1]), zB, t)
    rng = np.random.default_rng(3); sig = np.deg2rad(30.0)
    n = np.zeros_like(t); om = 0.0
    for i in range(1, len(t)):
        om += (-WN_A**2 * n[i-1] - 2 * ZETA_A * WN_A * om + sig * rng.standard_normal() / np.sqrt(DT)) * DT
        n[i] = n[i-1] + om * DT
    return dict(t=t, u=u, zA=zA, zB=zB, thA_det=thA_det, thB_det=thB_det, n=n, th=thA_det + n, thB=thB_det + n)


def causal_ma(x, win_s):
    k = int(win_s / DT); c = np.cumsum(np.r_[0, x]); i = np.arange(1, len(x) + 1)
    lo = np.maximum(i - k, 0); return (c[i] - c[lo]) / (i - lo)


if __name__ == "__main__":
    r = simulate()
    print("世界A/B 決定論応答の最大差[deg]", np.rad2deg(np.abs(r["thA_det"] - r["thB_det"]).max()))
    for f in (0.1, 0.4):
        h = H_freq(f) / K; gh = h * G_freq(f, WN_A, ZETA_A)
        print(f, "Hゲイン", abs(h), "位相", np.degrees(np.angle(h)), "GHゲイン", abs(gh), np.degrees(np.angle(gh)))
    print("zB最大[deg]", np.rad2deg(np.abs(r["zB"]).max()), "zA最大", np.rad2deg(np.abs(r["zA"]).max()))
