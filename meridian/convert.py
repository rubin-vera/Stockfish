"""Convert a legacy Lc0 LINEAR16 protobuf into Meridian's policy-only format."""
import gzip, struct, math, sys, hashlib, urllib.request
from pathlib import Path

def fields(data):
    pos=0
    def varint():
        nonlocal pos
        v=0
        for i in range(10):
            b=data[pos]
            pos+=1
            v|=(b&127)<<(7*i)
            if b<128:
                return v
        raise ValueError("invalid varint")
    while pos<len(data):
        key=varint()
        t=key&7
        if not t:
            value=varint()
        elif t in (1,2,5):
            n=varint() if t==2 else (4 if t==5 else 8)
            value=data[pos:pos+n]
            pos+=n
            if len(value)!=n:
                raise ValueError("truncated layer")
        else:
            raise ValueError("invalid wire type")
        yield key>>3,value

def layer(data):
    if not data: return []
    d=dict(fields(data))
    if d.get(4,1)!=1: raise ValueError("expected LINEAR16")
    lo,hi=[struct.unpack("<f",d[i])[0] for i in (1,2)]
    return [lo+(hi-lo)*(v/65535) for v, in struct.iter_unpack("<H",d[3])]

def load(path):
    with gzip.open(path,"rb") as f:
        net=dict(fields(f.read(128<<20)))
    fmt=dict(fields(net.get(4,b"")))
    arch=dict(fields(fmt.get(2,b"")))
    w=dict(fields(net[10]))
    blocks=[dict(fields(v)) for k,v in fields(net[10]) if k==2]
    return fmt,arch,w,blocks

def conv(data,nin,nout):
    d={k:layer(v) for k,v in fields(data)}
    weights=d[1]
    bias=d.get(2,[0.]*nout)
    if len(weights)!=9*nin*nout or len(bias)!=nout:
        raise ValueError("unexpected convolution shape")
    if 3 in d:
        for o in range(nout):
            scale=(d[5][o] if 5 in d else 1.)/math.sqrt(d[4][o]+1.e-5)
            bias[o]=(bias[o]-d[3][o])*scale+(d[6][o] if 6 in d else 0.)
            for i in range(o*nin*9,(o+1)*nin*9):
                weights[i]*=scale
    return weights+bias

def convert(path,out):
    fmt,a,w,blocks=load(path)
    if (fmt.get(1)!=1 or a.get(1)!=1 or a.get(4)!=2 or a.get(7,0)!=0
            or a.get(3) not in (3,4) or not 1<=len(blocks)<=64):
        raise ValueError("need a classical 112-plane ReLU tower with convolutional policy")
    n=len(layer(dict(fields(w[1]))[1]))//(112*9)
    if not 1<=n<=256: raise ValueError("invalid tower width")
    result=bytearray(struct.pack("<4sII",b"MRD1",n,len(blocks)))
    def put(values):
        result.extend(struct.pack("<%df"%len(values),*values))
    put(conv(w[1],112,n))
    for block in blocks:
        put(conv(block[1],n,n))
        put(conv(block[2],n,n))
        se={k:layer(v) for k,v in fields(block.get(3,b""))}
        h=len(se.get(2,[]))
        if h>512: raise ValueError("SE too wide")
        result.extend(struct.pack("<I",h))
        if h:
            for i,count in enumerate([n*h,h,2*n*h,2*n],1):
                if len(se[i])!=count: raise ValueError("invalid SE shape")
                put(se[i])
    put(conv(w[11],n,n))
    planes=len(layer(dict(fields(w[3]))[1]))//(9*n)
    if not 73<=planes<=128: raise ValueError("bad policy head")
    result.extend(struct.pack("<I",planes))
    put(conv(w[3],n,planes))
    Path(out).write_bytes(result)
    print(f"{n} channels, {len(blocks)} blocks, {planes} policy planes, {len(result)} bytes")

if __name__=="__main__":
    root=Path(__file__).resolve().parent
    src=Path(sys.argv[1]) if len(sys.argv)>1 else root/"tinygyal-8.pb.gz"
    if not src.exists() and len(sys.argv)==1:
        url="https://github.com/dkappe/leela-chess-weights/files/4432261/tinygyal-8.pb.gz"
        data=urllib.request.urlopen(url,timeout=45).read(2<<20)
        if hashlib.sha256(data).hexdigest()!="b6b55cb12f653f7321b79adfa5c87067762f23284f7799858b5db855add961a2":
            raise ValueError("Tiny Gyal checksum mismatch")
        src.write_bytes(data)
    convert(src,sys.argv[2] if len(sys.argv)>2 else root/"policy.mrd")
