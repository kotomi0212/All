import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams["font.family"]="Times New Roman";plt.rcParams["mathtext.fontset"]="stix"
fig,ax=plt.subplots(figsize=(6.4,3.6),dpi=220);ax.set_xlim(0,64);ax.set_ylim(0,36);ax.axis("off")
def bx(x,y,w,h,t,fc="#fff",ec="k",fs=9):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.2,rounding_size=0.8",fc=fc,ec=ec,lw=1.1))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,linespacing=1.4)
def ar(x0,y0,x1,y1): ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle="-|>",mutation_scale=11,lw=1.2,color="#444"))
bx(1,26,18,8,"(1) Head-fixed vs\nspace-fixed experiment",fc="#eef3fa")
bx(23,26,18,8,"(2) Sensitivity test with\nsinusoidal / sweep stimuli",fc="#eef3fa")
bx(45,26,18,8,"(3) Hypothesis test",fc="#eef3fa")
ar(19.5,30,22.5,30);ar(41.5,30,44.5,30)
bx(1,15.5,18,7.5,"Band $f_1$ where head-fixed\namplitude is larger",fc="#fdecea",ec="#c0392b")
bx(23,15.5,18,7.5,"Gain diagram $H_{vis}(s)$\nhigh-sensitivity band $f_2$",fc="#e8f5ee",ec="#2e8b57")
bx(45,15.5,18,7.5,"Does $f_1$ match $f_2$?",fc="#fff6e0",ec="#d9a21b")
ar(10,25.5,10,23.5);ar(32,25.5,32,23.5);ar(54,25.5,54,23.5)
ar(19.5,19.2,44.5,19.2) if False else None
bx(2,2,16,7,"Head-fixed",fc="#fdecea",ec="#c0392b");bx(24,2,16,7,"$G(H_{vis}(s))$",fc="#fff6e0",ec="#d9a21b",fs=10.5);bx(46,2,16,7,"Space-fixed",fc="#eef3fa")
ar(18.5,5.5,23.5,5.5);ar(40.5,5.5,45.5,5.5)
ax.text(32,11.8,"Can $G$ be constructed from the sensitivity function?",ha="center",fontsize=10,color="#555")
fig.savefig("fig1_flow_en.png",bbox_inches="tight",pad_inches=0.05)
