# Data

| File | Source | License |
|---|---|---|
| `time_series_covid19_confirmed_global.csv`, `time_series_covid19_deaths_global.csv`, `time_series_covid19_recovered_global.csv` | COVID-19 Data Repository by the Center for Systems Science and Engineering (CSSE) at Johns Hopkins University, https://github.com/CSSEGISandData/COVID-19, folder `csse_covid_19_data/csse_covid_19_time_series`, copied without changes on 26 December 2026 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `italy_mar_apr_2020.csv` | Dipartimento della Protezione Civile, COVID-19 Italia, https://github.com/pcm-dpc/COVID-19; four columns (date, currently infected, recovered, and deaths) for 51 days from 1 March 2020 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Publications that use the Johns Hopkins data should cite E. Dong, H. Du, and L. Gardner, *An interactive web-based dashboard to track COVID-19 in real time*, Lancet Infect. Dis. 20(5) (2020), 533-534, [10.1016/S1473-3099(20)30120-1](https://doi.org/10.1016/S1473-3099(20)30120-1).

The population sizes in `code/src/exp_other.py` are the values of the World Bank for 2020 ([SP.POP.TOTL](https://data.worldbank.org/indicator/SP.POP.TOTL), CC BY 4.0). For the six countries in `code/src/exp_real.py`, rounded values for 2020 are used, which are listed in Section 7.5 of the article.
