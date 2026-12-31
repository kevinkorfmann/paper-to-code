"""One-head illustration of pre-RoPE mean removal; standard library only."""
from math import cos, sin, sqrt, exp
from statistics import mean
import unittest


def add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def rotate(v, angle):
    x, y = v
    c, s = cos(angle), sin(angle)
    return (c*x - s*y, s*x + c*y)


def quarter_turn(v, position):
    x, y = v
    return ((x, y), (-y, x), (-x, -y), (y, -x))[position % 4]


def center(keys):
    return tuple(mean(c) for c in zip(*keys))


def q3(v):
    """Simulated symmetric 3-bit max-absolute quantization and dequantization.

    Seven representable integer levels (-3 to +3); one real-valued scale per
    key. No codebook, Hadamard transform, clipping calibration or packing.
    """
    scale = max(abs(x) for x in v) / 3
    if scale == 0:
        return (0., 0.)
    return tuple(scale * round(x / scale) for x in v)


def corrected_key(rotated, offset, quantizer=q3):
    return add(quantizer(sub(rotated, offset)), offset)


def attention(keys, query):
    scores = [sum(x*y for x,y in zip(k,query)) / sqrt(2) for k in keys]
    hi = max(scores)
    weights = [exp(x-hi) for x in scores]
    total = sum(weights)
    return [w/total for w in weights]


def mse(ref, other):
    return mean((x-y)**2 for a,b in zip(ref,other) for x,y in zip(a,b))


def l1(ref, other):
    return sum(abs(x-y) for x,y in zip(ref,other))


def experiment():
    # Four prompt keys cover one full turn. Estimate and freeze means there.
    # Remaining four keys were not used to compute either mean.
    keys = [(12., 0.)]*4 + [(12., 1.), (12., -2.), (12., 3.), (12., -1.)]
    rotated = [quarter_turn(k,i) for i,k in enumerate(keys)]
    pre = center(keys[:4]); post = center(rotated[:4])
    offsets = [quarter_turn(pre,i) for i in range(len(keys))]
    query = (.1,.2)  # Already rotated; a single later query.
    outcomes = {
        'unmodified_q3': [q3(k) for k in rotated],
        'post_mean_q3': [corrected_key(k,post) for k in rotated],
        'pre_mean_q3': [corrected_key(k,c) for k,c in zip(rotated,offsets)],
        'pre_mean_no_addback': [q3(sub(k,c)) for k,c in zip(rotated,offsets)],
    }
    ref = attention(rotated,query)
    return pre, post, {name:(mse(rotated[4:], v[4:]), l1(ref,attention(v,query))) for name,v in outcomes.items()}


def main():
    pre, post, results = experiment()
    print(f'prompt_pre_mean\t{pre[0]:.1f}\t{pre[1]:.1f}')
    print(f'prompt_post_mean\t{post[0]:.1f}\t{post[1]:.1f}')
    print('method\theldout_key_mse\tattention_l1')
    for name,(err,delta) in results.items():
        print(f'{name}\t{err:.6f}\t{delta:.6f}')
    # A shift of the generating mean after prefill defeats the premise.
    k = (0.,1.); offset=(12.,0.)
    print(f'shifted_key_baseline_mse\t{mse([k],[q3(k)]):.6f}')
    print(f'shifted_key_pre_mean_mse\t{mse([k],[corrected_key(k,offset)]):.6f}')


class TestOffset(unittest.TestCase):
    def test_prefill_before_vs_after_rotation(self):
        pre, post, _ = experiment()
        self.assertEqual(pre,(12.,0.))
        self.assertEqual(post,(0.,0.))

    def test_exact_rotation_and_addback(self):
        c, r = (12.,-.7), (.2,1.3)
        for angle in (0.,.31,1.2,9.7):
            k = rotate(add(c,r),angle)
            cr = rotate(c,angle)
            for x,y in zip(sub(k,cr),rotate(r,angle)):
                self.assertAlmostEqual(x,y,places=12)
            for x,y in zip(corrected_key(k,cr,lambda x:x),k):
                self.assertAlmostEqual(x,y,places=12)

    def test_zero_and_signed_quantization(self):
        self.assertEqual(q3((0.,0.)),(0.,0.))
        self.assertEqual(q3((12.,-1.)),(12.,0.))
        self.assertEqual(q3((3.,-2.)),(3.,-2.))

    def test_offset_removal_improves_this_fixture(self):
        _,_,r=experiment()
        self.assertGreater(r['unmodified_q3'][0],0)
        self.assertEqual(r['unmodified_q3'],r['post_mean_q3'])
        self.assertEqual(r['pre_mean_q3'],(0.,0.))

    def test_position_dependent_correction_is_not_softmax_invariant(self):
        # Equal shift on both logits cancels, rotated offset does not.
        keys=[(12.,0.),(0.,12.)]; q=(1.,0.)
        self.assertAlmostEqual(attention(keys,q)[0],attention([sub(k,(3.,4.)) for k in keys],q)[0])
        self.assertGreater(attention(keys,q)[0],.99)
        self.assertEqual(attention([(0.,0.)]*2,q),[.5,.5])
        self.assertGreater(experiment()[2]['pre_mean_no_addback'][1],.1)

    def test_stale_offset_can_make_quantization_worse(self):
        k=(0.,1.); c=(12.,0.)
        self.assertEqual(q3(k),k)
        self.assertEqual(corrected_key(k,c),(0.,0.))
        self.assertEqual(mse([k],[corrected_key(k,c)]),.5)


if __name__ == '__main__':
    main()
