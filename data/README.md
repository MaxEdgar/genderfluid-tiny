# Data

## Sources (official government statistics)

| Source | Country | Coverage | License/terms |
|--------|---------|----------|---------------|
| U.S. Social Security Administration baby names | United States | 1880-2025, names with 5+ occurrences per year | Public domain (U.S. government work) |
| U.S. Census Bureau 2020 first names | United States | 2020, frequently occurring first names by sex | Public domain (U.S. government work) |
| IBGE 2022 Census "Nomes no Brasil" | Brazil | 2022, names with 20+ holders nationwide, by recorded sex | Official IBGE public statistics |
| INSEE "Base prénoms" | France | 1900-2024 | Open License 2.0 (Etalab) |
| INE name statistics | Spain | Padron, names with 20+ holders | Reuse permitted with attribution |
| Institute for Language and Folklore | Sweden | Newborn top names 2023-2025 | Published statistics |
| PESEL register (Ministry of Digitisation) | Poland | Living people's first names, 2024 snapshot | dane.gov.pl open data (CC BY) |
| ONS baby names in England and Wales | United Kingdom | 1996-2025, all names given to 3+ babies per year | Open Government Licence v3.0 |
| National Records of Scotland | United Kingdom (Scotland) | 1974-2025, all first forenames registered, by sex | Official statistics (Crown copyright) |
| NISRA first-forename lists | United Kingdom (Northern Ireland) | 1997-2025, full first-forename lists by sex | Official statistics (Crown copyright) |
| CSO Irish babies' names (VSA50/VSA60) | Ireland | 1964-2025, names with 3+ occurrences per year | CC BY 4.0 |
| DVV forename statistics | Finland | 2026-08-04 snapshot, names with 5+ holders of the same sex | CC BY 4.0 |
| Statistik Austria first names of newborns | Austria | 1984-2025, by year, sex and political district | CC BY 4.0 |
| Statistics Norway table 10467 | Norway | 1880-2025, born persons by first name and sex | CC BY 4.0 |
| Meiji Yasuda Life newborn name survey | Japan | 2025 edition, kanji names labeled male/female/mixed | Public website; survey facts used, no raw counts published |
| Ministry of Public Security annual name reports | China | 2018-2021, top newborn names by sex (all four published reports) | Official government statistics via state media (People's Daily, China News, Xinhua, China Daily) |

## How the dataset is built

`python fetch_multinational_data.py`

1. Downloads the INSEE parquet from data.gouv.fr (cached in `data/raw/`).
2. Tries the full official SSA `names.zip` (all years, names with 5+
   occurrences per year; cached in `data/raw/ssa_names.zip`). ssa.gov blocks
   automated requests (HTTP 403), so it falls back to the Internet Archive's
   snapshot of the same official file, then to the aggregated local SSA
   file.
3. Parses the local Census file.
4. Downloads the Japan Meiji Yasuda name index and reads the China MPS
   name lists embedded in the fetcher.
5. Downloads the Spain INE, Sweden isoF and Poland PESEL files.
6. Downloads the U.K. files (ONS England and Wales, NRS Scotland, NISRA
   Northern Ireland), Finland DVV, Statistik Austria and Statistics Norway
   tables. Each download is written to a `.part` file and renamed only on
   success, so a dropped connection never leaves a truncated cache file.
7. Reads the Ireland CSO and Brazil IBGE snapshots committed in `data/`
   (see below).
8. Normalizes names and merges per-name counts by sex across all sources.
9. Labels by statistical association: >=85% of recorded records female ->
   `girl-associated`, >=85% male -> `boy-associated`, otherwise `uncertain`.
10. Weights rows by frequency (names with 10k+ records get full weight).
11. Splits 80/10/10 partitioned by normalized name, so a name never appears
    in two splits.

Japan and China contribute no raw birth counts (the survey and the reports
publish associations, not counts), so they use synthetic counts that
preserve the reported association: 100 for single-gender names, 50/50 for
mixed-gender names (which the threshold maps to `uncertain`).

## Committed snapshots

Two official sources have bulk endpoints that are too slow or large to call
on every dataset build. Their compact aggregates are committed in `data/`:

- `br_ibge_2022_names.csv.gz` (123,733 names, fetched 2026-12-21): official
  IBGE 2022 Census "Nomes no Brasil" data from the public names API,
  `https://servicodados.ibge.gov.br/api/v3/nomes/2022/localidade/0/ranking/nome?page=N&sexo=F|M`
  (2,446 girls' pages + 2,032 boys' pages, 30 names per page). Columns:
  `name,girl_count,boy_count`; counts are persons enumerated in the 2022
  Census by recorded sex.
- `ie_cso_names.csv.gz` (6,304 names, aggregated 2026-12-21): CSO PxStat
  tables VSA50 (boys) and VSA60 (girls), count statistic `C01`, summed over
  1964-2025. Columns: `name,girl_count,boy_count`; counts are birth
  registrations with that first name (names with 3+ occurrences per year).

Raw downloads (INSEE parquet, SSA zip, ONS/NRS/NISRA/FI/AT/NO files,
Spain/Sweden/Poland files) are cached in `data/raw/` and are gitignored.

In CI, the `prepare` job of `.github/workflows/train.yml` runs the same
fetcher on a GitHub runner before training. ssa.gov also blocked scripted
downloads from GitHub runners during the 2026-12 build, so the archive
fallback is normally used there as well.

## Coverage limits

Official per-name statistics broken down by sex exist for only a limited set
of countries. This build covers 16 sources across the United States, United
Kingdom (England and Wales, Scotland, Northern Ireland), Ireland, France,
Spain, Sweden, Poland, Finland, Austria, Norway, Brazil, Japan and China.
Most other countries either do not publish gendered name statistics or block
automated downloads. South Korea, Taiwan, Singapore, Indonesia, India and
Malaysia publish none in machine-readable form that could be fetched.
New Zealand's and Belgium's open-data portals blocked scripted downloads
during the 2026-12 build. The fetcher is structured so an additional source
is one function returning `{name: (girl_count, boy_count)}`.

## Adding a source

Write a `_load_<country>()` function that returns
`{normalized_name: (girl_count, boy_count)}`, register it in `sources` in
`main()`, and rerun `python fetch_multinational_data.py`.

## Hanzi and CJK support

Names in Chinese characters flow through the same pipeline as Latin names:
normalization uses NFKC (which folds fullwidth Latin produced by CJK input
methods while preserving hanzi and kana), and feature extraction operates on
Unicode code points, so hanzi n-grams hash correctly. The Japan and China
sources are what give the model actual CJK training signal; without them a
hanzi name would still run, but the prediction would be based on no
relevant training data.

## Dataset report

`data/dataset_report.json` records per-source unique-name counts, label
distribution, split sizes, and the total number of official records
(birth registrations and population/name-holder registers) covered.
