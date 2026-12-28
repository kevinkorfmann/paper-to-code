# Partial diploid genotypes: allele frequency is not hemizygous classification

This deterministic example runs **bcftools 1.23.1 / htslib 1.24** with
the official [fill-tags plugin](https://samtools.github.io/bcftools/howtos/plugin.fill-tags.html)
and [setGT plugin](https://samtools.github.io/bcftools/howtos/plugin.setGT.html).
The input is a five-site, four-sample synthetic biallelic VCF. AC and AN
count observed alternate and total allele copies; AF = AC/AN when AN > 0.
AC_Hemi counts alternate alleles classified as hemizygous, while NS
reports samples with data. Do not equate any of these with a diploid
population-frequency estimator under nonrandom missingness.

Compare three workflows (the Python example also extracts AC_Het and AC_Hom):

```sh
bcftools +fill-tags fixture.vcf -- -t AC,AN,AF,AC_Hemi
bcftools +fill-tags fixture.vcf -- -d -t AC,AN,AF,AC_Hemi
bcftools +setGT fixture.vcf -Ou -- -t './x' -n . \
  | bcftools +fill-tags -- -t AC,AN,AF,AC_Hemi
```

At position 10, GTs are 0/0, 0/1, ./1, 1/. In this version, the default
counts three alternate alleles out of six observed copies, AF=0.5, with
AC_Hemi=2. The documented `-d` option changes AC_Hemi to zero but leaves
AC, AN and AF unchanged. If you mean to omit *all* partially missing
diploid calls from allele-frequency calculations, explicitly mask them
with setGT before filling the tags: AC=1, AN=4, AF=0.25, NS=2.
At position 20 the partial genotypes instead carry reference alleles,
so this masking raises AF from 1/6 to 1/4. The fully haploid calls at
position 30 are left alone by the partial-missing mask; position 40 has
only fully called or completely missing diploids. At position 50 masking
removes the only observed alleles, yielding AN=0 and missing AF, not zero
frequency. The mixed-ploidy row is a constructed implementation control,
not a recommendation for biological ploidy handling.

These are observations about the pinned version and fixture, not a
claim that one strategy corrects allelic dropout or missing-not-at-random
bias. Choose the estimand and ploidy-specific QC policy before filtering.

Run with bcftools and its plugins on PATH, CPython 3.14.5;
no third-party Python packages, random draws, or external data.

```sh
python3 demo.py
python3 -m unittest -v demo
python3 demo.py | diff -u expected.tsv -
```
