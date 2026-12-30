# PopLDdecay2: same dosages, different phased LD

Six synthetic diploids, two biallelic autosomal SNPs 100 bp apart, no missing
observations. The genotypes at each site have alternate dosages
`(0, 2, 1, 1, 1, 1)`. With the same phased calls at both sites, the 12
haplotypes have 00/01/10/11 counts `(6, 0, 0, 6)`. Switch the phase of
three heterozygotes at the second site and the counts become `(3, 3, 3, 3)`.
Allele frequencies and every individual dosage remain the same.

For phased, fully observed chromosomes, the estimand is the squared
haplotype correlation, `r² = (p11 - p1*p2)^2 / (p1*(1-p1)*p2*(1-p2))`.
Here p1=p2=0.5. Exact rational arithmetic gives phased r²=1 and 0,
respectively. PopLDdecay2 v0.81 reports those same values from VCF.
The two panels serialize to byte-identical PLINK BED files, and the tool
reports 1.0000 from either BED and from the corresponding unphased VCF.
This is the tool's unphased result **for this fixture**, not proof of the
true underlying haplotype correlation for an unphased panel. The identical
BED files cannot distinguish the two phase configurations. Neither result
is a genetic map, estimate of LD corrected for sample size, or evidence
about population LD in a real cohort.

Explicit filters: MAF >= 0.005, heterozygote fraction <= 0.88, missing <= 0.25,
maximum pair separation 1 kb, one thread and `-OutType 3`. The reported
pair-distance column is 100 physical bp, not 100 cM. Every run gets a fresh
output prefix, because the tool can truncate existing prefix outputs.

## Reproduction

Tested locally with PopLDdecay2 tag `v0.81`, commit
`dce94534f73377bfbdc71f052126c10e50f0e4e8`, built using CMake and Apple clang
15.0.0 on arm64 macOS, htslib 1.24, Python 3.14.5. No random draws.
The example creates all fixture files itself, including standard variant-major
BED records from the synthetic dosages. No external data or upstream source
is included. Build the [official release](https://github.com/hewm2008/PopLDdecay2/releases/tag/v0.81)
using the instructions appropriate for your platform, then from this directory:

```sh
export POPLDDECAY2=/absolute/path/to/PopLDdecay2
python3 example.py
python3 -m unittest -v
python3 example.py | diff -u expected.txt -
```

Six tests passed locally; the checked output replayed byte-for-byte.

- [Da et al., PopLDdecay2, iMeta 2026](https://doi.org/10.1002/imt2.70211)
- [Official PopLDdecay2 v0.81 format documentation](https://github.com/hewm2008/PopLDdecay2/blob/v0.81/doc/FORMAT.md)
- [Official PLINK BED file format](https://www.cog-genomics.org/plink/1.9/formats#bed)
