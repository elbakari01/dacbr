# DA-CBR: Dispersion-Adaptive Concave Bridge–Ridge Estimation

Code and data for the paper **"Dispersion-adaptive concave bridge–ridge
estimation for high-dimensional negative binomial regression"** by Ibrahim
Bakari and M. Revan Özkale (Department of Statistics, Çukurova University).

DA-CBR is a penalized estimator for high-dimensional negative binomial (NB2)
regression. It combines an adaptive concave bridge penalty regularized at zero
with a ridge penalty, and profiles the dispersion jointly with the regression
coefficients. The estimator is fitted by a safeguarded algorithm built from
local linear approximation, iteratively reweighted least squares, and
coordinate descent, with backtracking on the coefficient step and an acceptance
check on the dispersion step so that the penalized objective does not increase
along the accepted iterates.

## Repository layout

```
dacbr-nb2/
├── src/
│   ├── dacbr_pipeline.py        # estimator, comparators, simulation + BCI application
│   └── make_paper_figures.py    # rebuilds BCI Figures 9, 10, 12 from stored results
├── data/
│   └── bci_counts_processed.csv # BCI tree-count design (50 plots × 225 species)
├── results/
│   ├── figures/                 # figures reported in the paper
│   ├── tables/                  # simulation and application summary tables (CSV)
│   ├── bci/                     # per-split BCI outputs used by the figures
│   └── metadata/                # package versions, run status, preprocessing report
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

## Environment

The results were produced with Python 3.12 and the exact package versions in
`results/metadata/package_versions.json`, pinned in `requirements.txt`:

```
pip install -r requirements.txt
```

The numerical kernels are JIT-compiled with Numba; the first run pays a
one-time compilation cost. Numerical thread pools are pinned to one thread per
worker inside the pipeline to keep results reproducible.

## Data

`data/bci_counts_processed.csv` holds counts of 225 tree species across the
fifty 1-ha plots of the Barro Colorado Island (BCI) forest-dynamics plot, from
the 1982 census distributed with the R package `vegan`. The response is the
count of *Alseis blackiana*; the remaining 224 species are predictors
(log-one-plus transformed inside the pipeline). The preprocessing summary is in
`results/metadata/bci_preprocessing_report.json`.

## Reproducing the results

1. **Simulation study and BCI application.** The pipeline is a self-contained
   module with a configuration block and a `main()` entry point (no argparse):

   ```
   python src/dacbr_pipeline.py
   ```

   Set the BCI data path in the configuration block to
   `data/bci_counts_processed.csv`. A full run (26 primary + 8 stronger-signal
   settings × 100 replications, plus the 20-split BCI application) takes several
   hours on a single machine; the recorded run took about 6.1 hours
   (`results/metadata/execution_status.json`). The provided `results/` directory
   lets you inspect every reported number without rerunning.

2. **Application figures.** Figures 9, 10 and 12 in the paper report the BCI
   application **without** the DA-CBR support refit and **without** the Poisson
   deviance. Rebuild them from the stored per-split results with:

   ```
   python src/make_paper_figures.py
   ```

   This reads `results/bci/real_BCI_raw.csv` and
   `results/bci/real_BCI_predictions.csv` and writes the three figures into
   `results/figures/`.

## Notes

- **Pipeline version.** These results were produced by the pipeline version
  tagged `DACBR33` (see `results/metadata/execution_status.json`). The code in
  `src/dacbr_pipeline.py` is that version.
- **Reported comparators.** The pipeline also computes a DA-CBR support refit
  and a Poisson deviance; the paper's application does not report these, so the
  corresponding figures are produced by `make_paper_figures.py`. The raw
  diagnostics remain in `results/tables/` for transparency.
- **Checkpoints.** Per-split `.pkl` checkpoints produced during a run are not
  included (they are large and not needed to reproduce the paper); see
  `.gitignore`.

## License

MIT — see `LICENSE`.
