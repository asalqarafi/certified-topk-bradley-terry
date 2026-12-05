# Certified adversarial top-k stability in Bradley–Terry models

Code, certificates, figures and LaTeX sources for the article

> B. Almogadwy and A. Alqarafi, *Electrical-Resistance Barrier Certificates for Adversarial Top-k Stability in Bradley–Terry Models* (submitted to *Mathematics*, MDPI).

The compiled manuscript is in `manuscript/main.pdf`.

## Contents

| Path | What it holds |
|---|---|
| `manuscript/` | LaTeX sources (MDPI class), bibliography, figures (`figures/*.pdf`, `*.png`) and the compiled PDF |
| `code/bt.py`, `code/cert*.py`, `code/audit_common.py` | Bradley–Terry fitting, effective resistances, edge-barrier certificates, exact branching and the audit procedure |
| `code/rigorous.py` | Ball-arithmetic verifier (python-flint / Arb) that re-proves every STABLE claim and every attack witness |
| `code/make_certificate.py`, `code/verify_certificate.py` | Produce and independently check a certificate file (Section 7, MLB 2023) |
| `code/verify_paper.py` | Re-checks the computable claims of the article; prints ALL OK |
| `code/exp*.py`, `code/app*.py` | Experiments on random instances and the sports applications |
| `code/figures/` | One script per figure and `make_figures.sh` |
| `code/fetch_data.sh` | Downloads the two public data files and checks their SHA-256 |
| `results/` | Outputs of the experiments (JSON/text) and the certificate file `results/bt22/cert_mlb810_ridge_k1_m2.json.gz` |

## Data

The data files are not stored here; `code/fetch_data.sh` downloads them into `data/` and checks that they are byte-identical to the files used in the article.

- Premier League 2023–24 results: football-data.co.uk (`E0.csv`).
- MLB 2023 results: Retrosheet game logs (`gl2023`). The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at https://www.retrosheet.org.

## Reproducing

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
bash code/fetch_data.sh
python code/verify_paper.py                                          # prints ALL OK
python code/verify_certificate.py results/bt22/cert_mlb810_ridge_k1_m2.json.gz   # VERIFIED (about 2 minutes)
bash code/figures/make_figures.sh                                    # regenerates manuscript/figures/
```

Run the scripts from the repository root. Random instances use the seeds stated in each script.

## License

Code: MIT (see `LICENSE`). Manuscript text and figures: © the authors. Fonts in `code/figures/fonts/`: GUST Font License.
