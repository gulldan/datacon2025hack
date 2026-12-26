**English** · [Русский](README.ru.md)

# DataCon 2025 · A virtual screening study

**None of the 814 candidates met all 13 criteria.** The strongest candidates met 10. Our team, Kvadriceps, reported this negative result and published the tables and tests behind it.

[Team slides · PDF, Russian](pres_datacon2025.pdf) · [Full report · Russian](REPORT.ru.md) · [Checks for the reported counts](tests/test_reported_numbers.py)

## What we learned

The project studied potential inhibitors of DYRK1A, a protein investigated in Alzheimer's research. We used computational models to rank candidates. A high rank and a pass on every criterion answer different questions. A ranking always has a first place, even if every candidate misses at least one requirement.

The criteria belong to this hackathon study. The results establish neither clinical safety nor efficacy.

## Check the result

The [test suite](tests/test_reported_numbers.py) recomputes counts from the [stored results table](step_04_hit_selection/results/panels/ligands_descriptors.parquet). This check needs no GPU. With [uv](https://docs.astral.sh/uv/) installed, run the following from the repository root.

```bash
uv run --no-project --python 3.12 --with pytest --with pyarrow pytest tests/test_reported_numbers.py -q -rs
```

Look for the test `test_no_molecule_passes_every_strict_criterion`. A skipped test means the check did not run. Make sure the results table is present. The checks cover screening counts only. Training metrics and generation statistics are reported separately.

[Study design](research.md) · [Workflow diagram](docs/diagrams/dyrk1a_pipeline.png) · [Continuous integration](.github/workflows/ci.yml) · [MIT license](LICENSE)
