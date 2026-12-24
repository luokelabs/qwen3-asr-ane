"""quant/unpack_encoder.py <x.mlmodelc> <out.npz>: every palettized matrix of a compiled Core ML model, decoded to its exact fp16 values."""
import sys,re,struct,numpy as np
d,out=sys.argv[1:3]; B=np.memmap(d+"/weights/weight.bin",np.uint8,"r"); T=open(d+"/model.mil").read()
def blob(off):
    s,_,size,data=struct.unpack("<IIQQ",bytes(B[off:off+24])); assert s==0xDEADBEEF,hex(s); return np.array(B[data:data+size])
def sh(s): return [int(x) for x in s.split(",")]
R={}
for m in re.finditer(r"(\w+)_to_fp16_palettized = constexpr_lut_to_dense\(indices = tensor<uint(\d), \[([\d, ]+)\]>\(BLOBFILE\(.*?offset = uint64\((\d+)\)\)\), lut = tensor<fp16, \[([\d, ]+)\]>\(BLOBFILE\(.*?offset = uint64\((\d+)\)\)\)\)",T):
    n,nb,s,o,ls,lo=m[1],int(m[2]),sh(m[3]),int(m[4]),sh(m[5]),int(m[6]); N=int(np.prod(s)); raw=blob(o)
    if nb==8: i=raw[:N]
    else: i=np.packbits(np.unpackbits(raw,bitorder="little")[:N*nb].reshape(N,nb),axis=1,bitorder="little")[:,0]
    G=ls[0]; lut=blob(lo).view(np.float16)[:G<<nb].reshape(G,1<<nb); R[n]=np.take_along_axis(lut,i.reshape(G,-1).astype(np.int64),1).reshape(s); R[n+"|bits"]=nb
np.savez(out,**R); print(len(R)//2,"matrices")
