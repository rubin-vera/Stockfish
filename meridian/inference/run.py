"""Standalone FP32 and INT8 Tiny Gyal 8 benchmark. Only NumPy and a C++20 compiler are required."""
import os, sys, subprocess, tempfile
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from convert import fields, load, layer

def params(msg):
    return {k:np.array(layer(v)) for k,v in fields(msg)}

def index(move,black,board):
    a,b=move[:2],move[2:4]
    if board[a].lower()=="k" and a[0]=="e" and b[0] in "cg":
        b=("a" if b[0]=="c" else "h")+b[1]
    dx=ord(b[0])-ord(a[0])
    dy=(int(b[1])-int(a[1]))*(-1 if black else 1)
    if len(move)==5 and move[4]!="n":
        k=64+3*(dx+1)+"rbq".index(move[4])
    elif sorted([abs(dx),abs(dy)])==[1,2]:
        k=56+[(1,2),(2,1),(2,-1),(1,-2),(-1,-2),(-2,-1),(-2,1),(-1,2)].index((dx,dy))
    else:
        length=max(abs(dx),abs(dy))
        direction=[(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1)]
        k=7*direction.index((dx//length,dy//length))+length-1
    return k,8-int(a[1]) if black else int(a[1])-1,ord(a[0])-97
def legal_indices(fen,moves):
    board={}
    for r,row in enumerate(fen.split()[0].split("/")):
        j=0
        for ch in row:
            if ch.isdigit(): j+=int(ch)
            else:
                board[chr(97+j)+str(8-r)]=ch
                j+=1
    mask=np.zeros(129,dtype='<i4')
    mask[0]=len(moves)
    for i,move in enumerate(moves):
        k,y,x=index(move,fen.split()[1]=="b",board)
        mask[i+1]=80*(8*y+x)+k
    return mask

def encode(history):
    fen=history[-1].split()
    black=fen[1]=="b"
    x=np.zeros((112,8,8))
    for h,f in enumerate(reversed(history)):
        for r,row in enumerate(f.split()[0].split("/")):
            j=0
            for ch in row:
                if ch.isdigit():
                    j+=int(ch)
                else:
                    c=("pnbrqkPNBRQK" if black else "PNBRQKpnbrqk").index(ch)
                    x[h*13+c,r if black else 7-r,j]=1
                    j+=1
    for i,ch in enumerate("qkQK" if black else "QKqk"):
        x[104+i]=ch in fen[2]
    x[108],x[109],x[111]=black,int(fen[4]),1
    return x

def reference(x):
    def conv(x,d):
        k=int(np.sqrt(len(d[1])/x.shape[0]/len(d.get(2,d.get(3)))))
        b=np.pad(x,((0,0),(k//2,k//2),(k//2,k//2)))
        win=np.lib.stride_tricks.sliding_window_view(b,(k,k),axis=(1,2))
        y=np.einsum("oikl,iyxkl->oyx",d[1].reshape(-1,x.shape[0],k,k),win)
        if 2 in d: y+=d[2][:,None,None]
        if 3 in d:
            y=(y-d[3][:,None,None])/np.sqrt(d[4][:,None,None]+1e-5)
            y=y*d[5][:,None,None]+d[6][:,None,None]
        return y
    x=conv(x,first).clip(0)
    for a,b,se in blocks:
        y=conv(conv(x,a).clip(0),b)
        h=(se[1].reshape(16,16)@y.mean((1,2))+se[2]).clip(0)
        scale,shift=np.split(se[3].reshape(32,16)@h+se[4],2)
        x=(x+y/(1+np.exp(-scale[:,None,None]))+shift[:,None,None]).clip(0)
    policy=conv(conv(x,pol1).clip(0),pol2)
    z=conv(x,val).clip(0).ravel()
    value=np.tanh(fc2@(fc1@z+b1).clip(0)+b2)
    return np.r_[value,policy.transpose(1,2,0).ravel()]

def pack(f):
    def write(a): np.asarray(a,dtype='<f4').tofile(f)
    def conv(d,i,o,k):
        wt=d[1].reshape(o,i,k*k)
        b=d.get(2,np.zeros(o))
        if 3 in d:
            scale=d[5]/np.sqrt(d[4]+1e-5)
            wt=wt*scale[:,None,None]
            b=(b-d[3])*scale+d[6]
        write(wt.transpose(2,1,0))
        write(b)
    conv(first,112,16,3)
    for a,b,se in blocks:
        conv(a,16,16,3)
        conv(b,16,16,3)
        for i in range(1,5): write(se[i])
    conv(pol1,16,16,3)
    conv(pol2,16,80,3)
    conv(val,16,32,1)
    write(fc1.reshape(128,32,64).transpose(2,1,0))
    for a in (b1,fc2,b2): write(a)
    if exporting: return
    for x in inputs: write(x.transpose(1,2,0))
    for x in inputs: write(reference(x))
    for mask in masks: mask.tofile(f)

if __name__=="__main__":
    src=Path(sys.argv[1]) if len(sys.argv)>1 else here.parent/"tinygyal-8.pb.gz"
    _,arch,w,tower=load(src)
    assert len(tower)==2 and arch[1]==1 and arch[4]==2 and arch[5]==1
    first,pol1,pol2,val=[params(w[i]) for i in (1,11,3,6)]
    blocks=[[params(block[i]) for i in (1,2,3)] for block in tower]
    fc1,b1,fc2,b2=[np.array(layer(w[i])) for i in (7,8,9,10)]
    fc1=fc1.reshape(128,2048)
    exporting="--export" in sys.argv
    if exporting:
        with (here.parent/"tiny.mrd").open("wb") as f:
            f.write(b"MRD2")
            pack(f)
        sys.exit()
    rows=[line.split(" | ") for line in (here/"boards.txt").read_text().splitlines()]
    inputs=[encode(row[:-1]) for row in rows]
    masks=[legal_indices(row[-2],row[-1].split()) for row in rows]
    print("Mean legal moves",np.mean([m[0] for m in masks]),flush=True)
    assert len(inputs)==64
    with tempfile.TemporaryDirectory() as tmp:
        data=Path(tmp)/"net.bin"
        with data.open("wb") as f: pack(f)
        exe=Path(tmp)/("test.exe" if os.name=="nt" else "test")
        width = os.getenv("MERIDIAN_VNNI", "0")
        if width not in ("0", "256", "512"):
            raise ValueError("MERIDIAN_VNNI must be 0, 256 or 512")
        print("INT8 dot product:", "AVX2" if width == "0" else width+"-bit VNNI", flush=True)
        subprocess.run([os.getenv("CXX","g++"),"-O3","-march=native","-std=c++20",
                        "-DMERIDIAN_VNNI="+width, "-pthread","-fno-math-errno","-mprefer-vector-width=256",
                        *["-D"+name for name in ("DIRECT","DENSE_INPUT","SCALAR_SKIP")
                          if os.getenv(name)=="1"],here/"speed.cpp","-o",exe],check=True)
        subprocess.run([exe,data,*sys.argv[2:]],check=True)
