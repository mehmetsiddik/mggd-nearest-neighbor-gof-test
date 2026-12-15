# Nearest-neighbour goodness-of-fit test for the multivariate generalised Gaussian distribution (MGGD)

Code, data and figures for the paper *"Nearest-Neighbour Goodness-of-Fit Testing for High-Dimensional Generalised Gaussian Distributions: Standardisation and Radial Reduction"* (Çadırcı and Ünal).

The test compares the standardised data with samples simulated from the fitted MGGD through nearest-neighbour counts and is calibrated by a parametric bootstrap that re-estimates all parameters. Two versions of the count are computed: the raw count and the count standardised with its exact permutation mean and variance (Proposition 1 of the paper; recommended). A radial Cramér–von Mises statistic is computed from the same fit.

## Repository structure
```
MGGD_NN_GoF.ipynb   all analyses in one notebook (estimators, test, real data, simulations, tables, figures)
data/
  images/           brick, grass, gravel texture images (CC0, from scikit-image)
  blocks/           wavelet-coefficient blocks used in the real-data section (n = 100, m = 100)
results/            stored simulation and real-data results (JSON / JSONL)
tables/             CSV files with the numbers of the paper's tables
figures/            figures of the paper (PDF)
src/mggd_nn.py      the test as an importable function (same code as Sections 2-3 of the notebook)
requirements.txt
```

## Setup
```
pip install -r requirements.txt
jupyter notebook
```
Open `MGGD_NN_GoF.ipynb` from this folder and run the cells from top to bottom. Sections 1 to 3 define the functions; the later sections can be run separately.

| Section | Content | Approx. run time |
|---|---|---|
| 1 | Setup | seconds |
| 2 | Estimators and statistics | seconds |
| 3 | The test as a function `mggd_nn_test(X, B, K, rho, seed)` | seconds |
| 4 | Texture images and wavelet blocks | seconds |
| 5 | Example: test on one texture | 10 s |
| 6 | Real-data results (B = 999, K = 100) | 7 min |
| 7 | Simulation tools and small demo | seconds |
| 8 | Full simulation study (off by default, `RUN_FULL = True`) | 1 h or more |
| 9 | p-values for the ECDF figure | 1 min |
| 10 | Supporting checks | up to 1 h |
| 11 | Tables (CSV files in `tables/`) | seconds |
| 12 | Figures 1 to 4 (PDF files in `figures/`) | seconds |

## Tables
| File | Content |
|---|---|
| `table_size_mggd.csv` | size under MGGD(beta) |
| `table_size_small_beta.csv` | size under MGGD(beta) for beta = 0.05 and 0.1 |
| `table_scatter_structures.csv` | size and power with AR(1), equicorrelated and diagonal scatter |
| `table_power.csv` | power against t3, t5, scale mixture, skewed and Laplace alternatives |
| `table_radially_matched.csv` | alternatives whose radial law is exactly that of an MGGD (clustered directions, scatter mixture, radius–direction dependence) |
| `table_sample_size.csv` | results for n = 50 and n = 200 |
| `table_rho.csv` | sensitivity to the regularisation parameter rho |
| `table_real_data.csv` | texture data: beta, statistics and p-values (standardised NN, raw NN, CvM) for rho = 0.1, 0.5, 0.9 |

Rejection rates are in per cent at the 5% level (1000 replications, 4 tests: standardised NN, raw NN, energy, radial CvM).
`results/full_bootstrap.jsonl` holds the full-bootstrap checks (B = 199, 500 replications).

## Using the test on your own data
```python
import sys; sys.path.append("src")
from mggd_nn import mggd_nn_test
X = ...                       # n x m numpy array, rows are observations
mggd_nn_test(X, B=199, K=10, rho=0.5, seed=1)
```
returns the estimated shape parameter and the standardised NN count (`Tstd_obs`, `p_nn_std`; recommended), the raw NN count (`T_obs`, `p_nn`) and the radial Cramér–von Mises statistic (`cvm_obs`, `p_cvm`) with their bootstrap p-values.

## Notes
- `results/results.jsonl` holds the numbers in the paper's simulation tables (112 designs). The standardised count uses no extra random numbers, so the NN, energy and CvM columns are identical to those of the previous version of the code. The two rows with (n, m) = (200, 400) were re-run with the same seeds after the lower search bound for beta was changed from 0.005 to 0.001; the code uses 0.001. These two rows have no stored median beta.
- Seeds are fixed. For the checked cases, the notebook reproduces the stored results exactly (gravel real-data analysis, and the simulation cells MGGD beta = 0.5 with m = 50 and t3 with m = 100). Small differences are possible with other library versions or hardware.
- The simulation uses a single process, so it also runs on Windows inside Jupyter.

## Data
### images/
512 x 512 8-bit grey-level images `brick`, `grass` and `gravel`, exported from scikit-image (`skimage.data`).
According to the scikit-image documentation, all three are released under the Creative Commons CC0 licence:

- brick: originally from CC0Textures (Bricks25); perspective transform, rotation, cropping and scaling applied by scikit-image
- grass: originally from DeviantArt (linolafett, Grass-01); cropped and converted to grey level
- gravel: originally from CC0Textures (Gravel04); rescaled, cropped and converted to grey level

### blocks/
- `<name>_blocks.csv`: 100 rows (observations) x 100 columns (a 10 x 10 block, row-major order), no header.
  Blocks come from the 256 x 256 diagonal detail subband of a one-level `db4` wavelet transform (periodic extension).
  Block origins are 20 coefficients apart (169 candidates); 100 are sampled without replacement with seed 2026.
- `<name>_origins.csv`: candidate index and position (row, column) of each block in the subband, in the same order.
