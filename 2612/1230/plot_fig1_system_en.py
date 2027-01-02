import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams["font.family"]="Times New Roman"; plt.rcParams["mathtext.fontset"]="stix"
fig,ax=plt.subplots(figsize=(7.2,2.55),dpi=250); ax.set_xlim(0,180); ax.set_ylim(0,60); ax.axis("off")
BL=("#eef3fa","#1f5fa8"); GR=("#e8f5ee","#2e8b57"); YE=("#fff6e0","#d9a21b"); RD=("#fdecea","#c0392b"); PU=("#f1eaf7","#7a4fa3")
def bx(x,y,w,h,t,c,fs=5.8,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.3,rounding_size=1.5",fc=c[0],ec=c[1],lw=1))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,linespacing=1.3,weight="bold" if bold else "normal")
def ar(x0,y0,x1,y1): ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle="-|>",mutation_scale=7,lw=1,color="#444",shrinkA=0,shrinkB=0))
W=22; X=[i*26.3 for i in range(7)]; H=15
yA,yC,yB=44,23,2
A=[("Experiment 1\nhead-fixed /\nspace-fixed\n(5 trials each)",BL),("AP COP\ndisplacement\nwaveform",BL),("Drift removal\n(linear\ndetrending)",BL),("FFT\n(amplitude\nspectrum)",BL),("Amplitude ratio\n$R(f)=$\n$A_{space}/A_{head}$",BL),("Any band with\n$R<1$\n(head > space)?\nPermutation test\n+ FDR",YE),("Band $\\Omega_1$",RD)]
for i,(t,c) in enumerate(A):
    bx(X[i],yA,W,H,t,c,bold=(i==6),fs=7.5 if i==6 else 5.8)
    if i: ar(X[i-1]+W+.5,yA+H/2,X[i]-.5,yA+H/2)
Bx=[0,40,80,120]; Bw=30
B=[("Experiment 2\nmulti-sine visual stimulus\n0.05–0.5 Hz, 46 freq.\n(5 trials)",GR),("Input: visual velocity\nOutput: AP COP\ndisplacement",GR),("Gain diagram\n$|H_{vis}(s)|$ vs. frequency",GR),("Any band with\nsignificantly higher gain?\nBootstrap 95% CI\nacross trials",YE)]
for i,(t,c) in enumerate(B):
    bx(Bx[i],yB,Bw,H,t,c)
    if i: ar(Bx[i-1]+Bw+.5,yB+H/2,Bx[i]-.5,yB+H/2)
bx(X[6],yB,W,H,"Band $\\Omega_2$",RD,fs=8,bold=True); ar(Bx[3]+Bw+.5,yB+H/2,X[6]-.5,yB+H/2)
# middle row (right to left)
bx(X[6],yC,W,H,"$\\Omega_1=\\Omega_2$ ?",YE,fs=8,bold=True)
ar(X[6]+W/2,yA-.5,X[6]+W/2,yC+H+.5); ar(X[6]+W/2,yB+H+.5,X[6]+W/2,yC-.5)
bx(X[4]-2,yC,2*W+8,H,"Visual suppression of sway acts in\nthe same frequency band,\nregardless of internal / external",PU)
ar(X[6]-.5,yC+H/2,X[4]-2+2*W+8+.5,yC+H/2)
bx(0,yC,X[3]+W-4,H,"Can a transfer function $G(H_{vis}(s))$ built from the gain diagram\nmake head-fixed sway approximately match space-fixed sway?",PU,fs=6.6,bold=True)
ar(X[4]-2-.5,yC+H/2,X[3]+W-4+.5,yC+H/2)
fig.savefig("fig1_system_en.png",bbox_inches="tight",pad_inches=0.03)
