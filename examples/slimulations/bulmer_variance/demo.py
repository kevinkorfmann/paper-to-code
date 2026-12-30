"""SLiM/Eidos two-locus Bulmer-type genetic-variance toy and exact checks."""
from fractions import Fraction as Q
from pathlib import Path
from math import sqrt
import json
import subprocess
import unittest

MODEL=Path(__file__).with_name('model.slim')
SEED=20261230
DRAWS=100000
HAPS=((0,0),(0,1),(1,0),(1,1))
MODES=('neutral','stabilizing','disruptive')


def moments(q):
    p=sum(f*a for (a,b),f in zip(HAPS,q,strict=True))
    s=sum(f*b for (a,b),f in zip(HAPS,q,strict=True))
    d=q[3]-p*s
    genic=p*(1-p)+s*(1-s)
    mean=p+s
    variance=sum(f*(a+b)**2 for (a,b),f in zip(HAPS,q,strict=True))-mean**2
    return {'pA':p,'pB':s,'D':d,'genic_variance':genic,'score_variance':variance}


def expected(mode,r):
    allowed=[h for h in HAPS if mode=='neutral' or ((sum(h)==1)==(mode=='stabilizing'))]
    q=[Q(0)]*4
    # Enumerate independently drawn homologs and whether the second marker switches.
    for a in allowed:
        for b in allowed:
            for h,w in ((a,1-r),((a[0],b[1]),r)):
                q[HAPS.index(h)]+=w/Q(len(allowed)**2)
    return q


def run(draws=DRAWS,seed=SEED):
    v=subprocess.run(['slim','-v'],check=True,text=True,capture_output=True).stdout.splitlines()[0]
    result=subprocess.run(['slim','-s',str(seed),'-d',f'DRAWS={draws}',str(MODEL)],
                          check=True,text=True,capture_output=True,timeout=30)
    rows={}
    for line in result.stdout.splitlines():
        if line.startswith('DATA,'):
            _,mode,r,*counts=line.split(',')
            c=tuple(map(int,counts)); r=Q(r)
            if sum(c)!=draws or len(c)!=4 or (mode,r) in rows:
                raise ValueError(f'Unexpected counts: {line}')
            rows[mode,r]=c
    if set(rows)!={(m,r) for m in MODES for r in (Q(0),Q(1,2))}:
        raise ValueError('Missing simulation arms')
    return v,rows


def summary():
    v,rows=run()
    result={'slim':v.split(',')[0].removeprefix('SLiM version '),'seed':SEED,'draws_per_arm':DRAWS,'arms':[]}
    for (mode,r),counts in rows.items():
        q=[Q(c,DRAWS) for c in counts]
        e=expected(mode,r)
        result['arms'].append({'mode':mode,'r':float(r),'counts':counts,
            'observed':{k:round(float(w),6) for k,w in moments(q).items()},
            'expected':{k:float(w) for k,w in moments(e).items()}})
    return result


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.version,cls.rows=run()

    def test_exact_distributions(self):
        self.assertEqual(expected('neutral',Q(1,2)),[Q(1,4)]*4)
        self.assertEqual(expected('stabilizing',Q(1,2)),[Q(1,8),Q(3,8),Q(3,8),Q(1,8)])
        self.assertEqual(expected('disruptive',Q(1,2)),[Q(3,8),Q(1,8),Q(1,8),Q(3,8)])

    def test_expected_marginals_fixed(self):
        for mode,r in self.rows:
            m=moments(expected(mode,r));self.assertEqual(m['pA'],Q(1,2));self.assertEqual(m['pB'],Q(1,2));self.assertEqual(m['genic_variance'],Q(1,2))

    def test_variance_decomposition(self):
        for mode,r in self.rows:
            p=moments(expected(mode,r));self.assertEqual(p['score_variance'],p['genic_variance']+2*p['D'])
        self.assertEqual([moments(expected('stabilizing',r))['score_variance'] for r in (Q(0),Q(1,2))],[0,Q(1,4)])
        self.assertEqual([moments(expected('disruptive',r))['score_variance'] for r in (Q(0),Q(1,2))],[1,Q(3,4)])

    def test_multinomial_draws(self):
        for (m,r),counts in self.rows.items():
            for c,q in zip(counts,expected(m,r),strict=True):
                mean=DRAWS*q; sd=sqrt(float(DRAWS*q*(1-q)))
                self.assertLessEqual(abs(float(c-mean)),6*sd+1e-12)

    def test_observed_decomposition(self):
        for counts in self.rows.values():
            m=moments([Q(c,DRAWS) for c in counts]);self.assertEqual(m['score_variance'],m['genic_variance']+2*m['D'])

    def test_seed_replay(self):
        self.assertEqual(run()[1],self.rows)


if __name__=='__main__':
    print(json.dumps(summary(),indent=2))
