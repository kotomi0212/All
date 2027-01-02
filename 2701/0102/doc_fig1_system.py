import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams["font.family"]=["Times New Roman","Yu Gothic","Meiryo"]; plt.rcParams["mathtext.fontset"]="stix"
fig,ax=plt.subplots(figsize=(9,3.5),dpi=250); ax.set_xlim(-2,182); ax.set_ylim(-2,62); ax.axis("off")
BL=("#eef3fa","#1f5fa8"); GR=("#e8f5ee","#2e8b57"); YE=("#fff6e0","#d9a21b"); RD=("#fdecea","#c0392b"); PU=("#f1eaf7","#7a4fa3")
def bx(x,y,w,h,t,c,fs=7.2,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.3,rounding_size=1.5",fc=c[0],ec=c[1],lw=1))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,linespacing=1.3,weight="bold" if bold else "normal")
def ar(x0,y0,x1,y1): ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle="-|>",mutation_scale=7,lw=1,color="#444",shrinkA=0,shrinkB=0))
W=22; X=[i*26.3 for i in range(7)]; H=15
yA,yC,yB=44,23,2
A=[("実験1\n映像固定・\n空間固定\n（各5試行）",BL),("COP前後\n変位波形",BL),("ドリフト除去\n（0.05 Hz以下,\n零位相LPF）",BL),("FFT\n（振幅スペクトル）",BL),("各周波数の振幅比\nR(f) = 空間 / 映像",BL),("RQ1  R < 1 の\n周波数帯はあるか\nクラスター\n並べ替え検定",YE),("帯域 Ω₁",RD)]
for i,(t,c) in enumerate(A):
    bx(X[i],yA,W,H,t,c,bold=(i==6),fs=9 if i==6 else 7.2)
    if i: ar(X[i-1]+W+.5,yA+H/2,X[i]-.5,yA+H/2)
Bx=[0,40,80,120]; Bw=30
B=[("実験2\n0.05–0.5 Hz の46周波数\n重ね合わせ視覚刺激\n（5試行）",GR),("入力：視覚刺激速度\n出力：COP前後変位",GR),("ゲイン線図\n|H_vis(s)|",GR),("RQ2  ゲインが有意な\n周波数帯はあるか\nコヒーレンス水準と\nブートストラップ区間",YE)]
for i,(t,c) in enumerate(B):
    bx(Bx[i],yB,Bw,H,t,c)
    if i: ar(Bx[i-1]+Bw+.5,yB+H/2,Bx[i]-.5,yB+H/2)
bx(X[6],yB,W,H,"帯域 Ω₂",RD,fs=9.5,bold=True); ar(Bx[3]+Bw+.5,yB+H/2,X[6]-.5,yB+H/2)
# middle row (right to left)
bx(X[6],yC,W,H,"RQ3\nΩ₁ = Ω₂ ？",YE,fs=9.5,bold=True)
ar(X[6]+W/2,yA-.5,X[6]+W/2,yC+H+.5); ar(X[6]+W/2,yB+H+.5,X[6]+W/2,yC-.5)
bx(X[4]-2,yC,2*W+8,H,"内的・外的を問わず\n視覚による振動抑制が効く\n周波数帯域は一致",PU)
ar(X[6]-.5,yC+H/2,X[4]-2+2*W+8+.5,yC+H/2)
bx(0,yC,X[3]+W-4,H,"RQ4  ゲイン線図から\n映像固定 → 空間固定の伝達関数\nG(H_vis(s)) は作れるか？",PU,fs=8.2,bold=True)
ar(X[4]-2-.5,yC+H/2,X[3]+W-4+.5,yC+H/2)
fig.savefig("2701/0102/doc_fig1_system.svg",bbox_inches="tight",pad_inches=0.03)
fig.savefig("2701/0102/doc_fig1_system.png",bbox_inches="tight",pad_inches=0.03)
