import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams["font.family"]=["Yu Gothic","Meiryo"]
fig,ax=plt.subplots(figsize=(6.4,3.6),dpi=220);ax.set_xlim(0,64);ax.set_ylim(0,36);ax.axis("off")
def bx(x,y,w,h,t,fc="#fff",ec="k",fs=8.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.2,rounding_size=0.8",fc=fc,ec=ec,lw=1.1))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,linespacing=1.4)
def ar(x0,y0,x1,y1): ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle="-|>",mutation_scale=11,lw=1.2,color="#444"))
bx(1,26,18,8,"① 映像固定 vs\n空間固定の実験",fc="#eef3fa")
bx(23,26,18,8,"② 正弦波・スイープ\n刺激による感度検証",fc="#eef3fa")
bx(45,26,18,8,"③ 仮説検証",fc="#eef3fa")
ar(19.5,30,22.5,30);ar(41.5,30,44.5,30)
bx(1,15.5,18,7.5,"頭固定の振幅が\n大きくなる帯域 f1",fc="#fdecea",ec="#c0392b")
bx(23,15.5,18,7.5,"ゲイン線図 H_vis(s)\n感度が高い帯域 f2",fc="#e8f5ee",ec="#2e8b57")
bx(45,15.5,18,7.5,"f1 と f2 は\n一致するか",fc="#fff6e0",ec="#d9a21b")
ar(10,25.5,10,23.5);ar(32,25.5,32,23.5);ar(54,25.5,54,23.5)
ar(19.5,19.2,44.5,19.2) if False else None
bx(2,2,16,7,"映像固定",fc="#fdecea",ec="#c0392b");bx(24,2,16,7,"G( H_vis(s) )",fc="#fff6e0",ec="#d9a21b",fs=9.5);bx(46,2,16,7,"空間固定",fc="#eef3fa")
ar(18.5,5.5,23.5,5.5);ar(40.5,5.5,45.5,5.5)
ax.text(32,11.8,"感度の関数から伝達関数 G を構成できるか",ha="center",fontsize=8.5,color="#555")
fig.savefig("abstract_fig1.png",bbox_inches="tight",pad_inches=0.05)
