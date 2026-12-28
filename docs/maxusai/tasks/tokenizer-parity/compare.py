"""Which texts got other token ids, and what is in them. usage: compare.py <corpus> <old ids> <new ids>"""
import collections
import struct
import sys
import unicodedata

t=open(sys.argv[1],"rb").read().split(b"\0")
def rd(p):
    b=open(p,"rb").read(); i=0; o=[]
    while i<len(b):
        k=struct.unpack_from("<i",b,i)[0]; o.append(struct.unpack_from(f"<{k}i",b,i+4)); i+=4+4*k
    return o
a,b=rd(sys.argv[2]),rd(sys.argv[3]); assert len(a)==len(b)==2*len(t),(len(a),len(b),len(t))
d=[i for i in range(len(t)) if a[2*i]!=b[2*i]]; print(len(d),"of",len(t),"texts differ; with special parsing",sum(a[2*i+1]!=b[2*i+1] for i in range(len(t))))
asc=[i for i in d if t[i].isascii()]; print("pure ASCII among them:",len(asc))
c=collections.Counter()
for i in d:
    s=t[i].decode()
    for x in {unicodedata.category(ch) for ch in s if ord(ch)>127}: c[x]+=1
print("non-ASCII categories in them:",c.most_common(12))
for i in sorted(d,key=lambda i:len(t[i]))[:14]: print(repr(t[i].decode()),[f"U+{ord(ch):04X} {unicodedata.category(ch)}" for ch in t[i].decode() if ord(ch)>127][:5],len(a[2*i]),"->",len(b[2*i]))
