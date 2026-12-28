"""20261225_全体進捗報告 の目標重心変位グラフ(SVG)を cop_slides.py の出力(COP前後変位)へ差し替えた _COP版.pptx を作る。
元のpptxは変更しない。使い方: py build_cop_pptx.py <元pptx> <出力pptx>"""
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE / "cop_slides"
SUBJ = ("mura", "kai", "otsubo")  # 被験者1,2,3

REPLACE = {}
for k, f in enumerate((0.2, 0.4)):
    for i, s in enumerate(SUBJ):
        REPLACE[f"ppt/media/image{45 + 3 * k + i}.svg"] = FIG / "waveforms" / f"{s}_{f}hz.svg"   # スライド13,14
        REPLACE[f"ppt/media/image{104 + 3 * k + i}.svg"] = FIG / "overlay" / f"{s}_{f}hz.svg"    # スライド29
REPLACE["ppt/media/image57.svg"] = FIG / "sine_and_sweep" / "kai_sine_and_sweep.svg"       # スライド16(被験者2)
REPLACE["ppt/media/image63.svg"] = FIG / "sine_and_sweep" / "otsubo_sine_and_sweep.svg"   # スライド19(被験者3)
REPLACE["ppt/media/image95.svg"] = FIG / "sweep" / "suzuki_ta_sweep_overlay.svg"          # スライド26(被験者4)
REPLACE["ppt/media/image96.svg"] = FIG / "sweep" / "mori_sweep_overlay.svg"               # スライド26(被験者5)

FRF = HERE / "cop_slides" / "frf"
REPLACE["ppt/media/image51.svg"] = FRF / "bootstrap_amplitude_trials_cop.svg"  # スライド15(上の6パネル。下の薄い「本実験では使用しない」図は触らない)
REPLACE["ppt/media/image64.svg"] = FRF / "cycle_frf_mura_0.2hz.svg"            # スライド20 被験者1
REPLACE["ppt/media/image65.svg"] = FRF / "cycle_frf_mura_0.4hz.svg"
for img, kind, f in ((66, "gain", "0.2"), (67, "gain", "0.4"), (68, "phase", "0.2"), (69, "phase", "0.4")):
    REPLACE[f"ppt/media/image{img}.svg"] = FRF / f"{kind}_boxplot_{f}hz_1cycle_first_red.svg"
for img, s, f in ((87, "kai", "0.2"), (88, "mura", "0.2"), (89, "otsubo", "0.2"),   # スライド24
                  (90, "kai", "0.4"), (91, "mura", "0.4"), (92, "otsubo", "0.4")):
    REPLACE[f"ppt/media/image{img}.svg"] = FRF / f"cycle_frf_{s}_{f}hz.svg"

TEXT_SLIDES = ("ppt/slides/slide13.xml", "ppt/slides/slide14.xml", "ppt/slides/slide29.xml")
FIRST_ONLY = {"ppt/slides/slide15.xml": ("目標重心変位の片振幅", "COP前後変位の片振幅")}


def px_svg(path):
    """matplotlibのSVGは単位がptなので、元ファイル(px指定)に合わせてpx(=pt*4/3)へ直す。"""
    text = path.read_text(encoding="utf-8")
    m = re.search(r'<svg\b[^>]*?width="([\d.]+)pt"\s+height="([\d.]+)pt"', text)
    w, h = (float(x) * 4 / 3 for x in m.groups())
    text = text.replace(m.group(0), m.group(0).replace(f'width="{m.group(1)}pt"', f'width="{w:g}"')
                        .replace(f'height="{m.group(2)}pt"', f'height="{h:g}"'), 1)
    return text.encode("utf-8")


def main(src, dst):
    assert Path(src) != Path(dst)
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename in REPLACE:
                data = px_svg(REPLACE[item.filename])
            elif item.filename == "ppt/slides/slide20.xml":
                # 元スライドには「1周期目」の赤丸を手で置いてあった。値が変わるので削除し、
                # 図(箱ひげ図)自体に第1周期の赤丸を描いている。凡例の赤丸(楕円 9)は残す。
                s = data.decode("utf-8")
                names = [f"楕円 {n}" for n in (30, 31, 32, 35, 36, 37, 40, 41, 42, 45, 46, 47)]
                for nm in names:
                    s, k = re.subn(r'<p:sp>(?:(?!</p:sp>).)*?name="%s"(?:(?!</p:sp>).)*?</p:sp>' % nm, "", s, flags=re.S)
                    assert k == 1, nm
                data = s.encode("utf-8")
                print(item.filename, "手置きの赤丸を削除", len(names))
            elif item.filename in FIRST_ONLY:
                old, new = FIRST_ONLY[item.filename]
                data = data.decode("utf-8").replace(old, new, 1).encode("utf-8")
                print(item.filename, "テキスト置換(1つ目のみ)")
            elif item.filename in TEXT_SLIDES:
                s = data.decode("utf-8")
                n = s.count("目標重心変位")
                data = s.replace("目標重心変位", "COP前後変位").encode("utf-8")
                print(item.filename, "テキスト置換", n)
            zout.writestr(item, data)
    print("saved", dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])
