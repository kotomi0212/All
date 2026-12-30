import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams["font.family"]=["Yu Gothic","Meiryo","MS Gothic"]
plt.rcParams["axes.unicode_minus"]=False
fig=plt.figure(figsize=(16,9),dpi=150)
B="#1f5fa8";R="#c0392b";G="#555"
def box(x,y,w,h,txt,fc="#eef3fa",ec=B,fs=12,bold=False):
    fig.patches.append(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.004,rounding_size=0.01",transform=fig.transFigure,fc=fc,ec=ec,lw=1.5))
    fig.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=fs,weight="bold" if bold else "normal",linespacing=1.5)
def arrow(x0,y0,x1,y1,c=G):
    fig.patches.append(FancyArrowPatch((x0,y0),(x1,y1),transform=fig.transFigure,arrowstyle="-|>",mutation_scale=22,lw=2,color=c))
# header
box(0.03,0.855,0.45,0.125,"【背景】Peterkaら：自然立位の動揺をモデル化\n感覚器・運動器・制御器が絡み合い、\n問題の切り分けが困難",fc="#fff6e0",ec="#d9a21b",fs=12,bold=True)
arrow(0.485,0.92,0.515,0.92)
box(0.52,0.855,0.45,0.125,"【本研究＝その基礎研究】重みの考えを排除し\n感覚器（＝推定器）のモデルを作る\n今回は【視覚】にフォーカス",fc="#fff6e0",ec="#d9a21b",fs=12,bold=True)
xs=[0.03,0.36,0.69];W=0.28
titles=["① 映像固定 vs 空間固定の実験","② 感度検証","③ 仮説検証"]
for x,t in zip(xs,titles):
    box(x,0.77,W,0.06,t,fc=B,ec=B,fs=15,bold=True)
    fig.texts[-1].set_color("w")
arrow(0.315,0.80,0.355,0.80);arrow(0.645,0.80,0.685,0.80)
f=np.linspace(0.01,3,400)
# panel1
box(0.03,0.58,W,0.17,"目的：視覚だけを変える対照実験\n（立位には視覚・前庭覚・体性感覚・PD制御器\nなどが複雑に絡むため）",fs=11)
ax=fig.add_axes([0.06,0.27,0.23,0.25])
sp=np.exp(-f/1.2)*0.8+0.05; hd=sp*(1+1.6*np.exp(-((f-0.5)/0.25)**2))
ax.plot(f,sp,c=B,lw=2.5,label="空間固定");ax.plot(f,hd,c=R,lw=2.5,label="映像固定（頭固定）")
ax.axvspan(0.3,0.75,color="#f5c6c0",alpha=.5);ax.text(0.52,hd.max()*1.02,"f1",ha="center",color=R,fontsize=14,weight="bold")
ax.set_xlabel("周波数");ax.set_ylabel("振幅");ax.set_xticks([]);ax.set_yticks([]);ax.legend(fontsize=10,loc="upper right")
for s in("top","right"):ax.spines[s].set_visible(False)
box(0.03,0.15,W,0.09,"望む結果：f1 で 映像固定の振幅 ＞ 空間固定の振幅\n→ f1 は視覚によって振動が抑えられている帯域",fc="#fdecea",ec=R,fs=11)
# panel2
box(0.36,0.58,W,0.17,"上記の特定周波数前後の正弦波刺激を\n被験者に印加 → ゲイン線図 H_vis(s) を得る",fs=11)
ax=fig.add_axes([0.39,0.27,0.23,0.25])
g=0.15+1.0*np.exp(-((f-0.5)/0.3)**2)
ax.plot(f,g,c="#2e8b57",lw=2.8);ax.axvline(0.5,ls="--",c=G);ax.text(0.52,1.2,"f2",color="#2e8b57",fontsize=14,weight="bold")
ax.set_ylim(0,1.4);ax.set_xlabel("正弦波刺激の周波数");ax.set_ylabel("ゲイン |H_vis|");ax.set_xticks([]);ax.set_yticks([])
for s in("top","right"):ax.spines[s].set_visible(False)
box(0.36,0.15,W,0.09,"望む結果：ある帯域 f2 で感度が高く、\nそれ以外では低い",fc="#e8f5ee",ec="#2e8b57",fs=11)
# panel3
box(0.69,0.62,W,0.13,"(a) ①の f1 と ②の f2 は一致するか\n→ 一致すれば、視覚が感度の高いその周波数を\n認識して制御していると分かる",fs=11)
box(0.69,0.44,W,0.15,"(b) 映像固定 → G(H(s)) → 空間固定\nという伝達関数が作れるか",fs=11)
box(0.69,0.30,0.065,0.09,"映像固定",fc="#fdecea",ec=R,fs=9)
box(0.795,0.30,0.08,0.09,"G(H(s))",fc="#fff6e0",ec="#d9a21b",fs=11,bold=True)
box(0.915,0.30,0.065,0.09,"空間固定",fc="#eef3fa",ec=B,fs=9)
arrow(0.76,0.345,0.79,0.345);arrow(0.88,0.345,0.91,0.345)
box(0.69,0.15,W,0.12,"感度で制御度合が変わるなら、\n感度の関数 H(s)（②）を使って\nG(H(s)) が作れるはず",fc="#fff6e0",ec="#d9a21b",fs=11)
fig.text(0.5,0.08,"仮説：視覚の感度はある周波数帯で高く、他の帯域では低い　→　そのため f1 で視覚が振動を抑えている",ha="center",fontsize=14,weight="bold",color=B)
fig.text(0.5,0.03,"※模式図（実データではない）",ha="center",fontsize=10,color=G)
fig.savefig(__file__.replace(".py",".png"))
