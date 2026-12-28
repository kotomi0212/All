"""出力図をA4印刷用PDFにまとめる。1ページ1図(縦横比で用紙向きを自動切替)、ページ上部に条件・図種・ページ番号。"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, JpegImagePlugin  # noqa: F401 (PDF保存に必要)
HERE = Path(__file__).resolve().parent
DPI = 200; A4 = (int(8.27 * DPI), int(11.69 * DPI))
F = lambda s, b=False: ImageFont.truetype("C:/Windows/Fonts/" + ("YuGothB.ttc" if b else "YuGothM.ttc"), s)
KIND = [("cop_ap_time", "COP AP 時刻歴"), ("cop_ap_time_dr", "COP AP 時刻歴（ドリフト除去後）"), ("cop_ap_fft", "COP AP FFT"), ("cop_ap_fft_dr", "COP AP FFT（ドリフト除去後）"), ("cop_ap_amp_phase_dr", "COP AP 振幅・位相スペクトル（ドリフト除去後）"),
        ("com_ap_time", "COM AP 時刻歴"), ("com_ap_time_dr", "COM AP 時刻歴（ドリフト除去後）"), ("com_ap_fft", "COM AP FFT"), ("com_ap_fft_dr", "COM AP FFT（ドリフト除去後）"), ("com_ap_amp_phase_dr", "COM AP 振幅・位相スペクトル（ドリフト除去後）"),
        ("cop_gain", "COP AP ゲイン・位相差（ドリフト除去後, 刺激速度に対して）"), ("com_gain", "COM AP ゲイン・位相差（ドリフト除去後, 刺激速度に対して）")]
SECTIONS = [
    ("A. 点群室（VR, AP視覚速度0.20 m/s）", HERE / "dotroom", [
        ("sine0.2", "単一正弦 0.2 Hz ×15周期 (75 s)"), ("sine0.4", "単一正弦 0.4 Hz ×15周期 (37.5 s)"),
        ("sweep0.2-0.4", "スイープUP 0.2→0.4 Hz ×5周期 (40.8 s)"), ("sweep0.1-0.5", "スイープUP 0.1→0.5 Hz ×5周期 (129.9 s)")]),
    ("A2. 点群室 ゲイン・位相差", HERE / "dotroom", [("phase", "全条件まとめ（刺激周波数成分のみ, 位相差=刺激−応答, 正=応答が遅れ）")]),
    ("B. 等速前後並進（廊下）", HERE / "constvel_corridor", [(f"const{v}", f"等速前後並進 {v} cm/s (94 s)") for v in (5, 10, 50, 100, 500)]),
    ("C. 近接格子（格子部屋）", HERE / "gridnear", [("band2_up", "sweep100 band2 UP 0.108→0.232 Hz"), ("band2_down", "sweep100 band2 DOWN 0.232→0.108 Hz"),
        ("band3_up", "sweep100 band3 UP 0.232→0.5 Hz"), ("band3_down", "sweep100 band3 DOWN 0.5→0.232 Hz"), ("rest", "静止 100 s")]),
]


def wrap(d, text, font, width):
    lines, cur = [], ""
    for ch in text:
        if d.textlength(cur + ch, font=font) > width: lines.append(cur); cur = ch
        else: cur += ch
    return lines + [cur]


def cover(items):
    pg = Image.new("RGB", A4, "white"); d = ImageDraw.Draw(pg); y = 60; W = A4[0] - 120
    d.text((60, y), "VR姿勢応答パイロット", font=F(40, True), fill="#176a78"); y += 60
    d.text((60, y), "COP・COM 被験者別結果まとめ（印刷用）", font=F(40, True), fill="#176a78"); y += 90
    lines = [
        "各図: 行=被験者、列=試行（5試行は重ねず分離）。最上段=提示した刺激速度（AP視覚速度）。seguchi(実験者本人)は含まない。",
        "COP: AP=(Mx-ob·Fy)/Fz, ML=(My+ob·Fx)/Fz（ob=-FpAz0, ML符号は暫定）。5 Hz 4次ゼロ位相LPF、刺激直前-1〜0 s平均を原点。AP:上=前。",
        "COM(AP): 園部・井上2019(台車固定)の式 (Mx-c·Fy)/(mb·g)。体重は刺激前の静止Fzから推定(未検証)。",
        "時刻歴: -5〜刺激終了 s(点線=刺激開始、刺激後の記録は不使用)。薄水色=生波形(LPFなし)、濃紺=2 Hz LPF、赤=0.05 Hz LPF(ドリフト)（COP・COMとも同じ）。FFT: 刺激区間(0〜終了)のみ。（COP軌跡・速度の図は本資料から除外）",
        "FFT: 線形トレンド除去+Hann窓+ゼロ詰め、片側振幅[mm]。単一正弦は縦破線=刺激周波数。スイープは区間全体のFFT(周波数別区間のFFTは本資料から除外)。",
        "被験者: 1=mura, 2=kai, 3=otsubo, 4=mori, 5=suzuki_ta。等速・近接格子は名前表記(1被験者1試行)。",
        "注意: 点群室は被験者ごとに点なし領域の位置が違う。等速・近接格子は点群室と映像・刺激が異なり、FFTは参考。",
    ]
    f = F(24)
    for l in lines:
        for i, w in enumerate(wrap(d, ("・" if True else "") + l if False else l, f, W - 30)):
            d.text((60 + (0 if i else 0), y), ("・" if i == 0 else "　") + w, font=f, fill="#222"); y += 38
        y += 12
    return pg, y + 20


def layout_pages(items, M=50, GAP=26, CAP=62):
    """items(画像)を縦向きA4に上から順に詰める。戻り値: ページごとの[(item, 縮小画像, y)] と各itemの開始ページ"""
    W, H = A4; avail_w = W - 2 * M; pages = [[]]; y = M; start = {}
    for it in items:
        im = Image.open(it[3]).convert("RGB"); k = avail_w / im.width
        maxh = H - 2 * M - CAP - 40
        if im.height * k > maxh: k = maxh / im.height
        im = im.resize((int(im.width * k), int(im.height * k)), Image.LANCZOS)
        if y + CAP + im.height > H - M - 30 and pages[-1]:
            pages.append([]); y = M
        start[id(it)] = len(pages)
        pages[-1].append((it, im, y)); y += CAP + im.height + GAP
    return pages, start


def main():
    items = []   # (section, condition, kind, path)
    for sec, folder, conds in SECTIONS:
        for key, cname in conds:
            for pre, kname in KIND:
                p = folder / f"{pre}_{key}.png"
                if p.exists(): items.append((sec, cname, kname, p))
    body, start = layout_pages(items)
    total = len(body) + 1
    cov, y = cover(items); d = ImageDraw.Draw(cov)
    d.text((60, y), "目次（条件ごとの開始ページ）", font=F(30, True), fill="#176a78"); y += 56; seen = set()
    for it in items:
        if (it[0], it[1]) not in seen:
            seen.add((it[0], it[1])); d.text((80, y), f"p.{start[id(it)] + 1}   {it[0].split('（')[0]} / {it[1]}", font=F(22), fill="#333"); y += 34
    pages = [cov]
    for n, lst in enumerate(body, start=2):
        pg = Image.new("RGB", A4, "white"); d = ImageDraw.Draw(pg)
        for it, im, y in lst:
            d.text((50, y), f"{it[0].split('（')[0]}  |  {it[1]}", font=F(26, True), fill="#176a78")
            d.text((50, y + 32), it[2], font=F(22), fill="#333")
            pg.paste(im, (50, y + 62))
        d.text((A4[0] - 50, A4[1] - 40), f"{n}/{total}", font=F(22), fill="#888", anchor="rs")
        pages.append(pg)
    out = HERE / "COP_COM_まとめ_印刷用.pdf"
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=DPI, quality=88)
    print(out, len(pages), "pages", round(out.stat().st_size / 1e6, 1), "MB", "figures", len(items))


if __name__ == "__main__":
    main()
