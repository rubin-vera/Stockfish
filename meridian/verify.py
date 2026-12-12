"""Independent NumPy policy reference for Tiny Gyal. Pass the raw .pb.gz path."""
import sys
import numpy as np
from convert import load, fields, layer
from bench import Engine, K

_,_,w,blocks=load(sys.argv[1])
def params(msg):
    return {k:np.array(layer(data)) for k,data in fields(msg)}
def conv(x,msg):
    d=params(msg)
    weight=d[1].reshape(-1,x.shape[0],3,3)
    windows=np.lib.stride_tricks.sliding_window_view(np.pad(x,((0,0),(1,1),(1,1))),(3,3),axis=(1,2))
    y=np.einsum("oikl,iyxkl->oyx",weight,windows)
    if 2 in d: y+=d[2][:,None,None]
    if 3 in d:
        y=(y-d[3][:,None,None])/np.sqrt(d[4][:,None,None]+1e-5)
        y=y*d[5][:,None,None]+d[6][:,None,None]
    return y
def forward(x):
    x=conv(x,w[1]).clip(0)
    for block in blocks:
        z=conv(conv(x,block[1]).clip(0),block[2])
        d=params(block[3])
        h=(d[1].reshape(len(d[2]),-1)@z.mean(axis=(1,2))+d[2]).clip(0)
        scale,bias=np.split(d[3].reshape(-1,len(h))@h+d[4],2)
        x=(x+z/(1+np.exp(-scale[:,None,None]))+bias[:,None,None]).clip(0)
    d=params(w[6])
    z=d[1].reshape(32,16)@x.reshape(16,64)
    z=((z-d[3][:,None])/np.sqrt(d[4][:,None]+1e-5)*d[5][:,None]+d[6][:,None]).clip(0)
    fc,b,head,bias=[np.array(layer(w[i])) for i in (7,8,9,10)]
    value=np.tanh(head@(fc.reshape(128,2048)@z.ravel()+b).clip(0)+bias[0])
    return conv(conv(x,w[11]).clip(0),w[3]),value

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

def check(e,fen,moves=""):
    placement,side,rights,_,clock,_=fen.split()
    board={}
    for r,row in enumerate(placement.split("/")):
        f=0
        for piece in row:
            if piece.isdigit(): f+=int(piece)
            else:
                board[chr(97+f)+str(8-r)]=piece
                f+=1
    boards=[board.copy()]
    for move in moves.split():
        a,b=move[:2],move[2:]
        clock=0 if board[a].lower()=="p" or b in board else int(clock)+1
        board[b]=board.pop(a)
        boards.append(board.copy())
        side="w" if side=="b" else "b"
    black=side=="b"
    x=np.zeros((112,8,8))
    for h,b in enumerate(reversed(boards[-8:])):
        for sq,piece in b.items():
            row=8-int(sq[1]) if black else int(sq[1])-1
            plane=("pnbrqkPNBRQK" if black else "PNBRQKpnbrqk").index(piece)
            x[13*h+plane,row,ord(sq[0])-97]=1
    for i,r in enumerate("qkQK" if black else "QKqk"): x[104+i]=r in rights
    x[108],x[109],x[111]=black,int(clock),1
    pred,value=forward(x)
    out=e.command("position fen "+fen+(" moves "+moves if moves else "")+"\npolicy","policyok")
    assert out[0].startswith('value ') and abs(value-float(out.pop(0).split()[1])) < 1e-4
    delta=[]
    for line in out[:-1]:
        move,z=line.split()
        delta.append(abs(pred[index(move,black,board)]-float(z)))
    print(len(delta),"moves, max absolute logit error",max(delta))
    assert max(delta)<1e-4

engine=Engine()
try:
    engine.mode("AB")
    start="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    check(engine,start)
    check(engine,start,"e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4")
    check(engine,K)
    check(engine,"r3k2r/8/8/8/8/8/8/4K3 b kq - 7 20")
    check(engine,"1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    check(engine,"4k3/8/8/8/8/8/6p1/4K2R b - - 0 1")
finally:
    engine.close()
