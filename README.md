# Nonlinear filtering and smoothing of a stochastic epidemic model with recorded recoveries and deaths

Code, data, and numerical results for the article

> J. Ghasemian, Y. Alipour, and P. Nabati, *Nonlinear filtering and smoothing of a stochastic epidemic model with recorded recoveries and deaths*, manuscript, 2026.

The article estimates the infected population of a stochastic epidemic model from noisy measurements of prevalence and from the records of recoveries and deaths. This repository contains the filter and smoother of the article, the methods with which they are compared, the data, and the results behind all tables and figures.

## Contents

| Folder | Content |
|---|---|
| `code/src` | all programs, with one file for each group of experiments |
| `code/results` | the results behind all tables and figures (`json`) and the forecasts for the reported data (`npz`) |
| `code/reproduction` | settings of the simulated examples, found from Table 1 of P. Nabati and A. Hajrajabi, *Nonlinear stochastic model for epidemic disease prediction by optimal filtering perspective*, Math. Methods Appl. Sci. 48(7) (2025), 8423-8439, [10.1002/mma.9929](https://doi.org/10.1002/mma.9929) (the reference paper) |
| `data` | the reported data, with their sources and licenses |

## Installation

Python 3.10 or later is required. The stored results were computed with Python 3.10.11, NumPy 2.2.6, SciPy 1.15.3, Numba 0.66.0, Matplotlib 3.10.9, and pandas 2.3.3 under Windows 11.

    pip install -r requirements.txt

## Use

    cd code/src
    python check_kernels.py     # quick checks of the compiled functions
    python tables.py            # rows of all tables from the stored results, written to paper/tables
    python figs.py              # all figures from the stored results, written to paper/figures
    bash run_all.sh             # all experiments

Finished blocks are skipped, so a stopped run can be started again. To compute everything from the beginning, choose an empty folder for the results:

    RES_DIR=../new bash run_all.sh

The environment variable `CPU` sets the number of threads. The numbers in `run_all.sh` are chosen for a processor with 32 threads. The computing time of each block is stored with its results.

All random numbers have fixed seeds, so the same versions of the packages give the same numbers. Other versions can change the last digits of the simulated results.

## Programs

| File | Content |
|---|---|
| `kernels.py` | compiled filters and smoothers: reference method, reduced method, extended Kalman filter for the measurements only, extended Kalman filter with the removal records and 1 or 20 Euler steps between two records (`record_ekf`, `record_ekf_fine`), and ensemble filter with the removal records |
| `fit.py`, `local.py` | iteration of expectation-maximization type for the parameters; time-varying transmission rate and forecasts for reported counts (`balanced`: forecast step of the article, in which the net growth rate returns to zero by the factor 0.9 a day; `ahead`: first version, which continued the trend of log beta) |
| `lab.py`, `bound.py` | simulated data, one-step forecasts, scores, and storage of results; lower bound of Theorem 2 |
| `exp_sets.py` | Tables 2 and 3 |
| `exp_orders.py` | orders of the error, Figure 3 |
| `exp_daily.py` | Tables 4 and 5; `known`: known parameters, `online`: all parameters are estimated again on every day from the data up to this day, `whole`: parameters from the whole series, `bound`: lower bound, `time_ms`: computing times |
| `exp_parts.py` | Tables 6 and 7 |
| `exp_exact.py` | comparison with the particle benchmark, Section 6.4 (names ending in `_drawn`: second design; in `_half`: half as many particles) |
| `exp_checks.py` | single numbers quoted in the text, with one job for each function in the file |
| `exp_real.py six`, `exp_real.py bars` | Table 8 (forecasts, six countries), Figure 5, and the ten days of Figure 8 of the reference paper |
| `exp_real.py italy` | 51 days of Italian data, with which the settings of Section 7.5 were chosen |
| `exp_six.py` | other numbers of Section 7.5: `blocks` (error ratios with bootstrap intervals, first 60 and later starting days), `splits` (splits after 30 to 90 days, Italy after 20 April 2020, share of the largest error), `records` (numbers between weekly counts), `weekly_exact` (the same with a particle method in the first 42 days), `windows` (all windows of ten days), `cover` (coverage and interval score), `no_records` (filter without the records), `constant_rate` and `constant_rate_84` (constant transmission rate, last 14 and 84 days), `likelihood_drift` (another drift in the likelihood estimate of beta), `settings` (other damping factors and windows), `population` (N twice too large), and `weekdays` (mean errors by weekday) |
| `exp_other.py` | 50 further countries of Section 7.5 (last column of Table 8, Table 9): `development` (30 countries on which the forecast step was chosen), `test` (20 countries used once), `summary`, `damped_reference` (least squares version of the reference method with the same damping), `weekly` (numbers between weekly counts), `first_stage` (combinations of forecasts that were tried and not used), and `conditions` (selection of the countries) |
| `exp_search.py` | check of the search for the noise levels in Section 7.5 with more starting points and a finer grid for all 26 countries; `exp_search.py table` prints the changes |
| `tables.py`, `figs.py` | table rows and figures |
| `run_all.sh` | runs all experiments |
| `check_kernels.py`, `fresh.py` | checks of the compiled functions; removal of outdated compiled files |

Some names in the code differ from the article: `reading` = measurement, `record` = removal records, `constants` = parameters, `terminal` = least squares fit of the end value, `monotone` = isotonic regression, `sizes` = weights from the mean and the scale of the increments, and `record_ekf_20` = extended Kalman filter with the removal records and 20 steps. The state is log I, so a series should end when fewer than one infected person is left. Point estimates are medians, exp(m).

## License

The programs and the results are available under the MIT License (see `LICENSE`). The files in `data` keep the licenses of their sources (see `data/README.md`).
