"""Deterministic two-SNP comparison of phased VCF and unphased PLINK BED."""
from collections import Counter
from fractions import Fraction
import gzip
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

NAMES = [f"S{i}" for i in range(1, 7)]
COUPLED = ("0|0", "1|1", "0|1", "0|1", "0|1", "0|1")
SWAPPED = COUPLED[:3] + ("1|0",) * 3
POSITIONS = (100, 200)


def dosages(gts):
    return tuple(sum(map(int, gt.replace("/", "|").split("|"))) for gt in gts)


def hap_counts(a, b):
    pairs = Counter((x, y) for g, h in zip(a, b) for x, y in zip(g.split("|"), h.split("|")))
    return tuple(pairs[k] for k in (("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")))


def exact_r2(counts):
    n = sum(counts)
    a = Fraction(counts[2] + counts[3], n)
    b = Fraction(counts[1] + counts[3], n)
    d = Fraction(counts[3], n) - a * b
    return d * d / (a * (1-a) * b * (1-b))


def write_vcf(path, a, b):
    header = ('##fileformat=VCFv4.2\n##contig=<ID=1,length=1000>\n'
              '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
              '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t' + '\t'.join(NAMES) + '\n')
    rows = ['\t'.join(['1', str(pos), f'v{pos}', 'A', 'G', '.', 'PASS', '.', 'GT', *gts])
            for pos, gts in zip(POSITIONS, (a, b))]
    path.write_text(header + '\n'.join(rows) + '\n')


def write_bed(prefix, a, b):
    """Directly encode a tiny standard variant-major BED (A1=A, A2=G).

    This is generated test data, not an implementation of a general converter.
    Codes 00=A1/A1, 10=heterozygous, 11=A2/A2. Phase is unrepresentable.
    """
    prefix.with_suffix('.fam').write_text(''.join(f'F {name} 0 0 0 -9\n' for name in NAMES))
    prefix.with_suffix('.bim').write_text(''.join(f'1 v{pos} 0 {pos} A G\n' for pos in POSITIONS))
    payload = bytearray(b'\x6c\x1b\x01')
    for gts in (a, b):
        codes = [{0:0, 1:2, 2:3}[n] for n in dosages(gts)]
        payload.extend(sum(v << (2*k) for k, v in enumerate(codes[i:i+4]))
                       for i in range(0, len(codes), 4))
    prefix.with_suffix('.bed').write_bytes(payload)


def tool_result(binary, flag, source, prefix):
    subprocess.run([binary, flag, str(source), '-OutStat', str(prefix), '-OutType', '3',
                    '-MaxDist', '1', '-T', '1', '-MAF', '0.005', '-Het', '0.88', '-Miss', '0.25'],
                   capture_output=True, text=True, check=True, timeout=30)
    with gzip.open(str(prefix) + '.LD.gz', 'rt') as f:
        lines = list(f)
    assert len(lines) == 2 and lines[0].split() == ['#chr','Site1','Site2','r^2','Dist'], lines
    chrom, a, b, r2, dist = lines[1].split()
    assert (chrom, int(a), int(b), int(dist)) == ('1', 100, 200, 100)
    return float(r2)


def run(binary=None):
    binary = binary or os.environ.get('POPLDDECAY2') or shutil.which('PopLDdecay2')
    if not binary:
        raise RuntimeError('Set POPLDDECAY2 to the built v0.81 executable.')
    with tempfile.TemporaryDirectory(prefix='popld-phase-') as tmp:
        work = Path(tmp)
        phases = {'coupled': (COUPLED, COUPLED), 'swapped': (COUPLED, SWAPPED),
                  'unphased': (tuple(g.replace('|','/') for g in COUPLED),)*2}
        values = {}
        for name, (a,b) in phases.items():
            vcf = work / (name+'.vcf')
            write_vcf(vcf, a,b)
            values[name] = tool_result(binary, '-InVCF', vcf, work/(name+'-out'))
        for name, (a,b) in [('bed_coupled', phases['coupled']), ('bed_swapped', phases['swapped'])]:
            p = work/name
            write_bed(p, a,b)
            values[name] = tool_result(binary, '-InPlink', p, work/(name+'-out'))
        assert (work/'bed_coupled.bed').read_bytes() == (work/'bed_swapped.bed').read_bytes()
    return values


def main():
    values = run()
    for name, g in [('coupled', COUPLED), ('swapped', SWAPPED)]:
        counts = hap_counts(COUPLED, g)
        print(f'{name}: haplotypes 00,01,10,11 = {counts}; exact phased r^2={float(exact_r2(counts)):.4f}')
    print(f'dosage at both sites, both panels: {dosages(COUPLED)}')
    for name, val in values.items():
        print(f'PopLDdecay2 {name}: r^2={val:.4f}, distance=100 bp')


if __name__ == '__main__':
    main()
