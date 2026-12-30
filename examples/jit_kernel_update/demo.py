"""One-row kernel-ridge inverse updates; original small educational example."""
from fractions import Fraction as Q
from math import exp
import unittest


def dot(a, b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def linear(a,b):
    return a*b


def mixed(a,b):
    return a*b + 0.8*exp(-(a-b)**2/(2*0.7**2))


def gram(xs, kernel, ridge):
    return [[kernel(a,b) + (ridge if i==j else 0)
             for j,b in enumerate(xs)] for i,a in enumerate(xs)]


def solve(a, b):
    """Independent tiny dense solve via pivoted elimination, preserving Fraction."""
    n = len(a)
    m = [list(r)+[v] for r,v in zip(a,b,strict=True)]
    for i in range(n):
        pivot = max(range(i,n),key=lambda j: abs(m[j][i]))
        m[i],m[pivot]=m[pivot],m[i]
        v = m[i][i]
        if v == 0:
            raise ValueError('singular system')
        m[i] = [x/v for x in m[i]]
        for k in range(n):
            if k!=i:
                c=m[k][i]
                m[k]=[x-c*y for x,y in zip(m[k],m[i],strict=True)]
    return [r[-1] for r in m]


def batch_prediction(xs,ys,q,kernel,ridge):
    return dot([kernel(q,x) for x in xs],solve(gram(xs,kernel,ridge),ys))


class Online:
    def __init__(self,kernel,ridge):
        if ridge<=0:
            raise ValueError('ridge must be positive')
        self.k,self.ridge=kernel,ridge
        self.xs,self.ys,self.p=[],[],[]

    def append(self,x,y):
        # For a single new pair, eliminate the old block. Only one scalar
        # Schur complement needs inversion; the old inverse is already known.
        cross=[self.k(z,x) for z in self.xs]
        v=[dot(row,cross) for row in self.p]
        s=self.k(x,x)+self.ridge-dot(cross,v)
        if s<=0:
            raise ValueError('non-positive Schur complement')
        n=len(v)
        self.p=[[self.p[i][j]+v[i]*v[j]/s for j in range(n)]+[-v[i]/s]
                for i in range(n)]+[[-w/s for w in v]+[1/s]]
        self.xs.append(x); self.ys.append(y)

    def forget(self,r):
        # The inverse of a retained principal block is not the principal
        # block of the old inverse. Eliminate the removed row/column first.
        if not 0<=r<len(self.xs):
            raise IndexError(r)
        keep=[i for i in range(len(self.xs)) if i!=r]
        old=self.p; denom=old[r][r]
        self.p=[[old[i][j]-old[i][r]*old[r][j]/denom for j in keep] for i in keep]
        self.xs.pop(r); self.ys.pop(r)

    def coeff(self):
        # Recompute coefficients by matrix-vector multiplication for clarity;
        # the paper also updates the coefficients with a low-rank correction.
        return [dot(row,self.ys) for row in self.p]

    def predict(self,q):
        return dot([self.k(q,x) for x in self.xs],self.coeff())


def fixture(kernel,ridge,convert):
    online=Online(kernel,ridge)
    for x,y in ((1,1),(2,3)):
        online.append(convert(x),convert(y))
    q=convert(1)
    initial=online.predict(q)
    online.append(convert(3),convert(4))
    expanded=online.predict(q)
    # Deliberately wrong baseline: merely slice the retained inverse block.
    naive=dot([kernel(q,x) for x in online.xs[1:]],
              [dot(row[1:],online.ys[1:]) for row in online.p[1:]])
    online.forget(0)
    retained=online.predict(q)
    batch=batch_prediction(online.xs,online.ys,q,kernel,ridge)
    return initial,expanded,naive,retained,batch


class Checks(unittest.TestCase):
    def test_linear_known_answers(self):
        self.assertEqual(fixture(linear,Q(1),Q),(Q(7,6),Q(19,15),Q(12,5),Q(9,7),Q(9,7)))

    def test_inverse_identity(self):
        o=Online(linear,Q(1))
        for x,y in [(1,1),(2,3),(3,4),(2,5)]:
            o.append(Q(x),Q(y))
        o.forget(1)
        g=gram(o.xs,o.k,o.ridge)
        for i,row in enumerate(g):
            for j in range(len(g)):
                self.assertEqual(dot(row,[r[j] for r in o.p]),int(i==j))

    def test_each_update_matches_fresh_fit(self):
        o=Online(mixed,.3)
        for x,y in [(1.,1.),(2.,3.),(2.,5.),(-1.,0.4)]:
            o.append(x,y)
            for q in (-.5,1.2,3.):
                self.assertAlmostEqual(o.predict(q),batch_prediction(o.xs,o.ys,q,o.k,o.ridge),places=11)
        for i in (1,0,1,0):
            o.forget(i)
            self.assertAlmostEqual(o.predict(.5),batch_prediction(o.xs,o.ys,.5,o.k,o.ridge),places=11)

    def test_mixed_kernel(self):
        vals=fixture(mixed,.3,float)
        self.assertAlmostEqual(vals[3],vals[4],places=12)
        self.assertGreater(abs(vals[2]-vals[4]),.01)

    def test_delete_last_and_rebuild(self):
        o=Online(linear,Q(1));o.append(Q(2),Q(3));o.forget(0)
        self.assertEqual(o.predict(Q(1)),0)
        o.append(Q(1),Q(8));self.assertEqual(o.predict(Q(1)),4)

    def test_nonpositive_regularization(self):
        with self.assertRaises(ValueError):
            Online(linear,Q(0))


def main():
    print('kernel\tinitial\tafter_add\tslice_only_wrong\tafter_forget\tbatch_refit')
    for name,k,ridge,f in [('linear_exact',linear,Q(1),Q),('linear_gaussian',mixed,.3,float)]:
        vals=fixture(k,ridge,f)
        print(name+'\t'+'\t'.join(f'{float(v):.6f}' for v in vals))


if __name__=='__main__':
    main()
