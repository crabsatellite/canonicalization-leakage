"""Integer audit of the two assignment endpoints with exact outward rounding.

Keep the input files under the same layout as rank_audit.py.  Only the verified
reader is shared.  The sign matching and rounding routines use integer arithmetic.
Python 3.11; see the paper for the exchange proof.
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement, permutations
from math import isqrt
import json
from rank_audit import read

def sgn(x, y):
    return int(x > y) - int(x < y)

def best(a, b):
    """Maximum signed win count for two sorted lists, including ties."""
    ar = br = len(a)-1
    al = bl = score = 0
    while al <= ar:
        if a[ar] > b[br]:
            score += 1
            ar -= 1
            br -= 1
        elif a[al] > b[bl]:
            score += 1
            al += 1
            bl += 1
        else:
            score -= int(a[al] < b[br])
            al += 1
            br -= 1
    return score

def rank2(x):
    """Twice the centered midranks. Input scores are only ordered or compared."""
    counts = Counter(x)
    before = 0
    mid = {}
    for v, cnt in sorted(counts.items()):
        mid[v] = 2*before + cnt - len(x)
        before += cnt
    return [mid[v] for v in x]

def enclosing(a, b, d=10**15):
    """Enclose a / sqrt(b) by adjacent multiples of 1/d using integer squares."""
    assert b > 0
    z = (a*d)**2
    m = isqrt(z//b)
    assert m*m*b <= z < (m+1)**2*b
    lo, hi = Fraction(m,d), Fraction(m+int(m*m*b != z),d)
    return (lo,hi) if a>=0 else (-hi,-lo)

def floor6(f):
    return (10**6*f.numerator)//f.denominator

def ceil6(f):
    return -floor6(-f)

def measure(name):
    y,f,_ = read(name)
    n,k = len(y), f.shape[1]-1
    g, h = rank2(y.tolist()),rank2(f[:,0].tolist())
    norm = sum(v*v for v in g)
    denom = k*k*norm*(n*(n*n-1)//3)
    assert norm and n*(n*n-1)%3 == 0
    canon_num = sum(a*b for a,b in zip(g,h))
    canon_den = norm*sum(b*b for b in h)
    c0,c1 = enclosing(canon_num,canon_den)
    rows = [sorted(r) for r in f[:,1:].tolist()]
    counts = [Counter(r) for r in rows]
    lo = hi = overlaps = pairs = 0
    for i in range(n):
        for j in range(i):
            overlaps += sum((counts[i]&counts[j]).values())
            if g[i] == g[j]:
                continue
            pairs += 1
            u,v = (i,j) if g[i] > g[j] else (j,i)
            w = g[u]-g[v]
            lo -= w*best(rows[v],rows[u])
            hi += w*best(rows[u],rows[v])
    tie = Fraction(2*overlaps,k*n*(n-1))
    lower = [x-tie for x in enclosing(lo,denom)]
    upper = [x+tie for x in enclosing(hi,denom)]
    assert floor6(lower[0]) == floor6(lower[1])
    assert ceil6(upper[0]) == ceil6(upper[1])
    return dict(n=n,k=k,pairs=pairs,numerators=[lo,hi],denominator_squared=denom,
                overlap_count=overlaps,tie=str(tie),C_numerator=canon_num,
                C_denominator_squared=canon_den,C_millionths=[floor6(c0),ceil6(c1)],
                outer_millionths=[floor6(lower[0]),ceil6(upper[1])])

def test_small():
    total = 0
    for k in range(1,6):
        for a in combinations_with_replacement(range(3),k):
            for b in combinations_with_replacement(range(3),k):
                scores = [sum(sgn(x,y) for x,y in zip(a,c)) for c in permutations(b)]
                assert (min(scores),max(scores)) == (-best(b,a),best(a,b))
                total += 1
    return total

EXPECTED = dict(npn=[-379924,630920],all=[855410,952931],
                control_duplicate=[898006,966994],control_noise=[895475,968408],
                control_smiles_aug=[925621,967399],**{'7x_augment':[966724,979083]})
if __name__ == '__main__':
    assert __debug__, "Do not turn off assertions"
    count = test_small()
    panels = {m:measure(m) for m in EXPECTED}
    for m,t in EXPECTED.items():
        assert panels[m]['outer_millionths'] == t, (m,panels[m])
    gap1 = panels['npn']['C_millionths'][0]-panels['npn']['outer_millionths'][1]
    gap2 = panels['7x_augment']['outer_millionths'][0]-panels['all']['outer_millionths'][1]
    assert gap1 > 157000 and gap2 > 13700
    print(json.dumps(dict(small_cases=count,panels=panels,
                          min_gap_millionths=[gap1,gap2]),indent=2))
