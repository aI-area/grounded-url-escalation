# Data

## Contents

```
data/
  sources/TR-1.csv.gz   TR-2.csv.gz   TR-3.csv.gz                    training sources
  targets/TE-1.csv.gz   TE-2.csv.gz   TE-3.csv.gz   TE-4.csv.gz   TE-5.csv.gz   external test sets
  held_out/TE-6.csv.gz                                             held-out test set
  corpus/corpus.csv                                                labelled corpus (download, see below)
```

Every file is a gzip-compressed, UTF-8 CSV file with two columns:

| Column | Type | Meaning |
|---|---|---|
| `url` | string | the URL as collected (the scheme may be absent) |
| `phishing` | 0 / 1 | 1 for phishing, 0 for legitimate |

The row order is the one used in all experiments; the position of a row is its identifier in every prediction file.

## Datasets

The files of TR-1 to TE-5 are the versions after strict cross-pair deduplication, in which no URL occurs in more than one dataset. TE-6 is distributed in full; its primary rows are selected in code (see below).

| ID | Name | Role | Period | Phishing | Legitimate | Total |
|---|---|---|---|---:|---:|---:|
| TR-1 | PhishStorm | training source | 2014 | 47,902 | 48,009 | 95,911 |
| TR-2 | GramBeddings | training source | 2019–2021 | 376,037 | 399,006 | 775,043 |
| TR-3 | phishing_site_urls | training source | 2019 | 156,329 | 392,924 | 549,253 |
| TE-1 | MultiSource-2025 | external test | Jan–Jun 2025 | 46,002 | 52,946 | 98,948 |
| TE-2 | PhishTank | external test | Jan 2026 | 32,175 | 31,682 | 63,857 |
| TE-3 | StealthPhisher2025 | external test | 2025 | 90,924 | 72,969 | 163,893 |
| TE-4 | CatchPhish-DS2 | external test | 2019 | 11,941 | 42,189 | 54,130 |
| TE-5 | PILU-60K | external test | 2022 | 19,438 | 32,889 | 52,327 |
| TE-6 | TemporalShift-120K | held-out test | Sep 2025–Jun 2026 | 56,400 | 63,600 | 120,000 |

SHA-256 checksums of all files are listed in `SHA256SUMS`; verify them with `sha256sum -c SHA256SUMS` from this directory.

**Curated for this study.** TE-1 was built in June 2025 from four threat-intelligence feeds (URLHaus, PhishStats, Phishing.Database and OpenPhish), collected at one-week intervals to reduce domain-wise similarity, with legitimate URLs from Common Crawl, Wikipedia citations, GitHub README files, Stack Overflow hyperlinks and deep links of popular sites. TE-2 was built on 15 January 2026 from PhishTank, with legitimate URLs sampled as for TE-1.

**Held-out test set.** TE-6 (TemporalShift-120K) is the temporal test set of the ExpertFusion study (Hussain et al., 2026), with phishing URLs collected between September 2025 and June 2026. It played no part in the development of the framework. The paper reports its primary rows: every URL whose normalised form (no scheme, leading `www.` or final slash) occurs in the corpus, a training source or TE-1 to TE-5 is removed, and repeated URLs are dropped, which leaves 105,154 URLs (41,562 phishing, 63,592 legitimate). `grounded_escalation.data.held_out_rows` selects them; `analysis/held_out.py` also reports all 120,000 rows.

**Public datasets.** TR-1 (PhishStorm), TR-2 (GramBeddings), TR-3 (phishing_site_urls), TE-3 (StealthPhisher2025), TE-4 (CatchPhish-DS2) and TE-5 (PILU-60K) are redistributed here in their deduplicated form for reproducibility. Please cite the original publications listed in the paper when using them; their original terms of use apply.

The URLs are reproduced as collected. Phishing URLs may contain third-party names, addresses or tracking parameters inserted by attackers; they are research data and must not be visited outside a controlled environment.

## Labelled corpus

Stage I, the corpus memory and the equal-data baselines use a public aggregate of labelled URLs, too large to include here:
<https://www.kaggle.com/datasets/somanshumahajan/65-lakh-urls-labelled-as-1-and-0>.

Download it and save it as `data/corpus/corpus.csv` with the columns `url` and `phishing`. `scripts/prepare_data.py` cleans it (lower-casing, adding a missing scheme, truncating to 512 characters and removing strings of five characters or fewer), which leaves 6,093,263 URLs, and splits it by registered domain into 5,968,379 training and 124,884 validation URLs (20,000 validation domains).

## Splits

`scripts/prepare_data.py` derives every split deterministically:

- each training source is split 80/10/10 into training, validation and test rows by registered domain (`tldextract` with its bundled suffix list), so no domain crosses partitions;
- the development rows of a transfer from source *i* to source *j* are the test rows of *j* whose cleaned URL does not occur in the training rows of *i*;
- the external test sets are scored in full and are never used for fitting or model selection.
