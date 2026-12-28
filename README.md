**English** · [Русский](README.ru.md)

# DataCon 2025 · A virtual screening study

**None of the 814 candidates met all 13 criteria.** Our team, Kvadriceps, reported this negative result and published the tables and tests behind it.

![Number of candidates by criteria met. The largest group, 264 candidates, met seven. No candidate met more than ten.](docs/preview/counts-en.png)

Of the 814 candidates, **23 met ten criteria**, the highest count in the study. The most common result was seven, with 264 candidates. The chart counts each row of the [saved table](step_04_hit_selection/results/panels/ligands_descriptors.parquet) once using the [13 rules in the tests](tests/test_reported_numbers.py).

## What we learned

The project studied potential inhibitors of DYRK1A, a protein investigated in Alzheimer's research. We used computational models to rank candidates. A high rank and a pass on every criterion answer different questions. A ranking always has a first place, even if every candidate misses at least one requirement.

The criteria belong to this hackathon study. The results establish neither clinical safety nor efficacy.

## Check the result

Maksim Kleshchenok [added automated checks](https://github.com/gulldan/datacon2025hack/commit/0f7929dc200a438ebb06c98f06d0cd3de77b5152) that recompute the counts from the [stored results table](step_04_hit_selection/results/panels/ligands_descriptors.parquet). You can run the checks without a GPU. With [uv](https://docs.astral.sh/uv/) installed, run the following from the repository root.

```bash
uv run --no-project --python 3.12 --with pytest --with pyarrow pytest tests/test_reported_numbers.py -q -rs
```

The [test suite](tests/test_reported_numbers.py) includes [a check of the team’s main finding](https://github.com/gulldan/datacon2025hack/commit/fbe65708b06419818c48bc7b701edca4d7f64ebf), `test_no_molecule_passes_every_strict_criterion`. A skipped test means the check did not run. Make sure the results table is present. The tests check candidate counts and summary statistics from the saved table. Training metrics and generation statistics are reported separately.

[Study design](research.md) · [Workflow diagram](docs/diagrams/dyrk1a_pipeline.png) · [Continuous integration](.github/workflows/ci.yml) · [MIT license](LICENSE)

[Team slides · PDF, Russian](pres_datacon2025.pdf) · [Full report · Russian](REPORT.ru.md)
