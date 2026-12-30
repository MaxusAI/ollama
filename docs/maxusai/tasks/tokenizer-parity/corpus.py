"""Texts for the tokenizer check: pieces of this repo, hand-written cases for what splitters get wrong (contractions,
case, digits, spaces, scripts, emoji, chat tags), and random strings by Unicode category. Seeded, so two runs on one tree agree.
usage: corpus.py <repo root> <out: NUL-separated texts>"""
import glob
import random
import sys
import unicodedata
random.seed(426); W=sys.argv[1]; out=[]
# real text: this repo's code and docs, in pieces
for pat in("**/*.go","**/*.md","**/*.py","**/*.ts*","**/*.json","**/*.mdx","**/*.sh"):
    for f in random.sample(L:=glob.glob(W+"/"+pat,recursive=True),min(len(L),120)):
        try: s=open(f,encoding="utf8").read()
        except Exception: continue
        for _ in range(4):
            i=random.randrange(max(1,len(s))); out.append(s[i:i+random.choice([40,200,1200])])
# hand-written: what the split fixes are about
base=["I'll we'LL THEY'RE Don't don’t it's IT'S i'm I'M ’tis","iPhone McDonald's HTTPServer camelCase XMLHttpRequest ÉCOLE École ßtraße İstanbul ıspanak ǅungla Ǆ ǆ ΣΊΣΥΦΟΣ σίσυφος",
"1 12 123 1234 12345 1234567890 3.14159 1,234,567.89 0x1F 1e-10 ١٢٣٤ १२३४ ⅷ ² ½ ①","Hello   world \t tab\n\n\nnew\r\nline  \n  \n x","   leading","trailing   ","\n","\n\n"," ","  ","\t\t","a\u00a0b\u3000c\u2009d",
"Größe naïve façade Žluťoučký kůň úpěl ďábelské ódy","Быстрая коричневая лиса прыгает","这是一个测试。你好，世界！","日本語のテキストとカタカナ、ひらがな","한국어 텍스트입니다","نص عربي للاختبار مع تشكيلٍ","טקסט בעברית","ภาษาไทยไม่มีช่องว่าง","हिन्दी पाठ परीक्षण","Việt Nam Tiếng Việt","ქართული ᲥᲐᲠᲗᲣᲚᲘ","👨‍👩‍👧‍👦 🇦🇺 👍🏽 ❤️ 🙂","e\u0301 é n\u0303 ñ Å Å","\ufeffBOM","\u200bzero\u200dwidth","!!!??? ... --- *** /// \\\\ {}[]()<>","<|im_start|>user\nhi<|im_end|>","<|start|>assistant to=user<|message|>","<think>\nok\n</think>","[INST] hi [/INST]","<start_of_turn>user","\"a\":\"b\",\"c\":[1,2,3]","foo_bar__baz--qux.quux/x@y.com https://a.b/c?d=e&f=%20g#h"]
out+=base+[a+b for a in base for b in random.sample(base,6)]
# random text by Unicode category, and mixtures
cats={}
for cp in range(0x20,0x30000):
    if 0xD800<=cp<0xE000: continue
    cats.setdefault(unicodedata.category(chr(cp)),[]).append(chr(cp))
keys=[k for k in cats if k!="Cn"]
for _ in range(9000):
    ks=random.sample(keys,random.randint(1,5)); s=""
    for _ in range(random.randint(1,14)):
        k=random.choice(ks+["Lu","Ll","Nd","Zs"]); s+="".join(random.choice(cats[k]) for _ in range(random.randint(1,5)))
    out.append(s)
asc="".join(chr(c) for c in range(32,127))+"\n\t\r"
for _ in range(6000): out.append("".join(random.choice(asc) for _ in range(random.randint(1,60))))
al="abcXYZ'’ 019.,-\n\t_éÉßſKİ"
for _ in range(6000): out.append("".join(random.choice(al) for _ in range(random.randint(1,40))))
out=[s.replace("\0","") for s in out]; out=[s for s in out if s]
open(sys.argv[2],"wb").write(b"\0".join(s.encode("utf8","ignore") for s in out)); print(len(out),"texts",sum(map(len,out)),"characters")
