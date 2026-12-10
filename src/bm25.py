"""Small BM25 keyword search (no extra packages) and rank fusion, used next to the embeddings.

Words are cut to their first 5 letters so that German forms match (dekliniert / Deklination).
"""
import math
import re
from collections import Counter

STOP = set("wie was wer wo wann und oder man ist sind die der das ein eine mit im in den dem es "
           "zu auf für von bei nach als wird werden".split())


def stems(text):
    out = []
    for w in re.findall(r"[a-zäöüß]+", text.lower()):
        if w in STOP or len(w) < 3:
            continue
        out.append(w[:5])
    return out


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.tf = [Counter(stems(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = (sum(self.len) / len(docs)) if docs else 1.0
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def top(self, q, k=30):
        """Indexes of the best documents, best first; documents without any match are left out."""
        qs = stems(q)
        sc = []
        for i, t in enumerate(self.tf):
            s = 0.0
            for w in qs:
                f = t.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            sc.append((s, i))
        return [i for s, i in sorted(sc, reverse=True)[:k] if s > 0]


def fuse(*ranked_lists, c=60):
    """Reciprocal rank fusion: ids that rank high in several lists come first. Returns [(id, score)]."""
    score = {}
    for lst in ranked_lists:
        for rank, cid in enumerate(lst):
            score[cid] = score.get(cid, 0) + 1 / (c + rank)
    return sorted(score.items(), key=lambda x: x[1], reverse=True)
