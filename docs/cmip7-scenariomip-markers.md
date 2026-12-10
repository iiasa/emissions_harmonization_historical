# emissions_harmonization_historical: Reproducing the CMIP7 ScenarioMIP marker scenarios

This file describes the notebooks of the `emissions_harmonization_historical` workflow that were used to produce the
CMIP7 ScenarioMIP marker scenario emissions (Van Vuuren et al., 2026, https://doi.org/10.5194/gmd-19-2627-2026),
what each of them generates and the order in which to run them.

## Setup

1. Clone the repository and install [git lfs](https://git-lfs.com/) and [pixi](https://pixi.sh/latest).
1. Create the environment and fetch the large files tracked with git lfs:

   ```sh
   git lfs install
   git lfs pull
   pixi install
   ```

   (`make virtual-environment` does the same, plus `pre-commit install`.)
1. Log in to the IIASA scenario explorer, needed by `5090` to download the scenarios:

   ```sh
   pixi run ixmp4 login <your-username>
   ```

1. Create a Zenodo token, needed by `5089` to download the published history and infilling database:
   copy `.env.sample` to `.env` and paste the token into `ZENODO_TOKEN`
   (the deposit permissions listed in `.env.sample` are only needed for uploading).
1. The notebooks are run with `pixi run python scripts/drive-500x-series.py`.
   Every block in that script is switched off by default (`notebook_prefixes = []` after each block):
   comment out that line for the steps you want to run, and set the IAMs in `iams`.
   To run a single notebook instead, start `pixi run jupyter lab`, open the notebook's `.py` file in `notebooks/`
   (jupytext opens it as a notebook), set the values in the `parameters` cell (e.g. `model = "MESSAGE"`) and run all cells.

## A. History creation

The history is already prepared and published on Zenodo (see Shortcuts below),
so most of this section is not needed to run the markers: you can start directly from `5089`.
The exception is `5022`, `5025` and `5026`: their outputs (WMO 2022 emissions and CMIP7 GHG inversions) are not on Zenodo
but are read by `5190`, so run them once before infilling. They are quick (`5025` downloads a few small files from ESGF).
The rest of the section documents how the published history was created.

| Notebook | What it does / what it generates | Required by |
|---|---|---|
| `4999_process-CEDSCMIP7` | Downloads the CEDS-CMIP gridded anthro + aircraft files from ESGF one species at a time, sums them to annual national totals, then deletes the raw files.<br>→ `CEDS_CMIP_PROCESSED_DB` (`data/processed/ceds-cmip/0001`). Parameters `species`, `species_esgf`; looped over 10 species in `drive-500x-series.py`. Not numbered 50xx, so easy to miss. | History: `5001` |
| `5000_download-CEDS` | Downloads CEDS `v_2025_03_18` aggregate + supplementary-extension zips from "CEDS v_2025_03_18 Aggregate Data" (https://zenodo.org/records/15059443).<br>→ `data/raw/ceds/v_2025_03_18/`. | History: `5001`, `5029` (extension files) |
| `5001_process-CEDS` | Converts the CEDS country × sector CSVs to IAMC format and cross-checks them against the ESGF version from 4999. Also writes the aviation/shipping by-fuel CSV.<br>→ `CEDS_PROCESSED_DB` (`processed/ceds/202511261223`). | History: `5011` |
| `5006_process-BB4CMIP7` | Downloads the BB4CMIP7 smoothed biomass-burning files from ESGF one species at a time, sums them to annual × sector × country, then deletes the raw files. This is the heavy step: tens of GB per run, hours.<br>→ netCDF in `interim/bb4cmip7/202511040855/`. Parameters `species`, `species_esgf`; looped over 10 species in the drive script. Needs `data/raw/gfed4/iso_mask.nc` from `git lfs pull`. | History: `5007` |
| `5007_format-BB4CMIP7` | Formats the 5006 output into IAMC style, renaming Kosovo etc.<br>→ `BB4CMIP7_PROCESSED_DB` (`processed/bb4cmip7/202512032146`). | History: `5011` |
| `5010_create-region-mapping` | Clones `IAMconsortium/common-definitions`, checks out `7e32405` and writes one ISO3 → native-region file per model.<br>→ `data/processed/region-mapping/7e32405…/`. | History: `5011` |
| `5011_create-history-for-gridding` | Combines CEDS (anthro) + BB4CMIP7 (burning) at country level, adds the CDR sectors and aggregates to every marker model's native regions.<br>→ `country-history_<id>.csv` + `interim/history-for-harmonisation/<id>/gridding-history_<id>.feather`. | History: `5029`; final gridding history (published on Zenodo) |
| `5021_download-and-process-gcb` | Downloads GCB 2024v1.0 national land-use-change CO2 and processes the global totals.<br>→ `GCB_PROCESSED_DB`. | History: `5029` (CO2 AFOLU) |
| `5022_process-wmo-2022-data` | Processes the WMO 2022 Ozone Assessment emissions (Montreal gases) and the CMIP7 inverse emissions. The raw data is committed in `data/raw/wmo-2022`.<br>→ `WMO_2022_PROCESSED_DB` (`202512071232`). | History: `5029`; also `5095`, `5190` |
| `5023_download-and-process-velders-2022-data` | Processes Velders et al. 2022 HFC scenarios (the raw `.dat` file is committed).<br>→ `VELDERS_ET_AL_2022_PROCESSED_DB`. | History: `5029`; also `5095` |
| `5024_process-adam-2022-data` | Processes HFC-23 from Adam et al. 2024 (raw CSV committed).<br>→ `ADAM_ET_AL_2024_PROCESSED_DB`. | History: `5029` |
| `5025_download-cmip7-ghg-data` | Downloads the CMIP7 global-mean GHG concentrations (CR-CMIP-1-0-0) from ESGF.<br>→ `data/raw/cmip7-ghgs/`. | History: `5026` |
| `5026_process-cmip7-ghg-data` | Inverts the concentrations into emissions for the few species with no other source.<br>→ `CMIP7_GHG_PROCESSED_DB`. | History: `5029`; also `5190` |
| `5027_download-and-process-rcmip-data` | Downloads RCMIP v5.1.0 emissions (what CMIP6 used) from S3.<br>→ `RCMIP_PROCESSED_DB`. | History: `5029`; also `5195` |
| `5029_create-history-for-global-workflow` | Builds the 52-species global history (GCB, WMO, Velders, Adam, CMIP7-GHG and RCMIP gap filling, plus the gridding history summed to World). "Includes extensions and other trickery."<br>→ `interim/history-for-harmonisation/<id>/global-workflow-history_<id>.feather` + plots. | History: final global-workflow history (published on Zenodo) |

## B. Marker harmonisation and infilling

| Notebook | What it does / what it generates |
|---|---|
| `5089_set-emissions-history-and-infilling-db` | Downloads the published history (Zenodo 17845154) and infilling DB (17844114).<br>→ fills `HISTORY_HARMONISATION_DB` (`purpose` = gridding / global_workflow) and `INFILLING_DB`. |
| `5090_download-scenarios` | Logs in to ixmp4 and downloads one model's scenarios (`markers_only=True` → the pinned marker versions in `MARKERS`).<br>→ `RAW_SCENARIO_DB` (`data/raw/scenarios/<DOWNLOAD_SCENARIOS_ID>/`) + `versions.json`. |
| `5091_check-reporting` | Checks which required variables the model reports.<br>→ Excel report only. **OPTIONAL** check. |
| `5092_check-internal-consistency` | Checks that sectors/regions sum to the totals.<br>→ Excel report only. **OPTIONAL** check (5093 runs gcages' own checks anyway). |
| `5093_pre-processing` | gcages CMIP7 pre-processing (`ReaggregatorBasic`): reaggregates to gridding sectors and builds the global-workflow set.<br>→ `PRE_PROCESSED_SCENARIO_DB`. |
| `5094_harmonisation` | aneris harmonisation of the gridding and global levels to the history, with per-model overrides from `data/raw/harmonisation_overrides/`. Checks mass against the country history.<br>→ `HARMONISED_SCENARIO_DB` + `harmonised-gridding_<model>.csv` (the concordia input). |
| `5095_create-infilling-database` | Builds the infilling DB from the harmonised scenarios currently in the DB plus WMO/Velders, so the result depends on which models you ran.<br>→ files in `INFILLING_DB_INTERIM_DIR` (Zenodo upload commented out). |
| `5190_infilling` | Infills missing species (silicone + WMO/Velders/CMIP7-GHG rules).<br>→ `INFILLED_SCENARIOS_DB` (stage `complete`). |
| `5191_extension` | Extends all markers to 2500 using the hard-coded per-marker storylines. Runs on the whole ensemble at once: it crashes if any of the 7 markers is missing.<br>→ `INFILLED_SCENARIOS_DB_EXTENSIONS` + CSVs in `EXTENSIONS_OUT_DIR`. **REQUIRED only if** extensions are in scope (they are part of the published marker product). Run with `iam="all_iams"`. |
| `5194_post-process-emissions` | Post-processes emissions (reporting names, aggregates) for upload.<br>→ `POST_PROCESSED_TIMESERIES_DB` (read by `scripts/extract-emissions-results.py`). **OPTIONAL** for harmonisation/infilling; needed for the sharepoint/extract products. Run after 5191. |

## C. Climate (5195–5196)

| Notebook | What it does / what it generates |
|---|---|
| `5195_run-simple-climate-model` | Runs MAGICC (v7.6.0a3 default, 600 members) on the infilled (or extended, `run_w_extensions`) scenarios.<br>→ `SCM_OUTPUT_DB`. |
| `5196_post-process-simple-climate-model-output` | Computes quantiles, exceedance probabilities and categories from the SCM output.<br>→ the `POST_PROCESSED_METADATA_*` / `POST_PROCESSED_TIMESERIES_*` DBs. |

## Shortcuts: what can be skipped with the published Zenodo data

Both records are public (published 2025-12-07). `5089` downloads both into the local DBs.

- **History set-up (section A, `4999`–`5029`) can be skipped, except `5022`, `5025` and `5026`** (needed by `5190`, see section A). The published history is at
  <https://zenodo.org/records/17845154>: gridding, country and global-workflow history, built with the same IDs as in
  `constants_5000.py` on `main`. This saves the ESGF downloads (tens of GB) and hours of processing.
- **Building the infilling database (`5095`) can be skipped too.** The published database is at
  <https://zenodo.org/records/17844114> (`infiling-db_202512021030_…`, with a `versions.json` of the scenario versions it was built from).
  Using it also avoids the order dependence of `5095`.

## Extras: Analysis and comparison (52xx–55xx)

| Notebook | What it does / what it generates |
|---|---|
| `5200_explore-results` | Plots of warming/categories across markers. Figures only. |
| `5201_erf-breakdown` | ERF breakdown over time ("very custom"). Figures only. |
| `5201_low-analysis` | Dynamics of the low scenarios. Figures only. Duplicate 5201 number. |
| `5202_run-delta-breakdown-between-scenarios` | Attributes warming differences between scenarios to species. Figures only. |
| `5203_examine-fgas-infilling` | Inspects the F-gas infilling against the infilling DB. Figures only. |
| `5205_extensions_plotting` | Plots of the 2500 extensions vs history. Figures only. |
| `5210_marker-exploration` | Marker comparison plots from the climate post-processing. |
| `5211_AIM_variants` | Compares AIM scenario variants. |
| `5214_vl-fgas-infilling` | VL-specific F-gas infilling check (reads the output folders directly). |
| `5300_diff-over-time` | Diffs two hard-coded old `emissions-for-sharepoint` runs (2025-08-18 vs June). |
| `5400_compare-markers-against-zenodo` | Compares local `INFILLED_SCENARIOS_DB` (+ extensions) with the published marker emissions, Zenodo 18497404 (`ScenarioMIP_emissions_marker_scenarios_v0.1.xlsx`, expected in the working dir). **USEFUL**: this is the ready-made "did I reproduce it?" check for #188. Check whether v0.1 or v0.2 (both in ~/Downloads) is the right reference. |
| `5500_run-ar6-style` | Runs the raw scenarios through the AR6 workflow for comparison.<br>→ `AR6_LIKE_SCM_OUTPUT_DB`. |
| `5501_run-delta-breakdown-between-workflows` | AR6-style vs CMIP7-style warming difference breakdown. Figures only. |

## Minimal run orders

**Using the published history (recommended):**
1. `5089` (once): download the published history and infilling database.
1. `5022` → `5025` → `5026` (once): WMO 2022 and CMIP7 GHG inputs that `5190` needs and Zenodo does not provide.
1. Per marker model: `5090` → (`5091`, `5092`) → `5093` → `5094` → `5190`.
1. Extensions, once all 7 markers are infilled: `5191` with `iam="all_iams"` (extends to 2500).
1. Per marker model: `5194`.
1. `5400`: compare the result with the published marker emissions.

**How the published history was created (for reference, not needed to run the markers):**
`4999` (×10 species) → `5000` → `5001` → `5006` (×10 species) → `5007` → `5010` → `5011` →
`5021` → `5022` → `5023` → `5024` → `5025` → `5026` → `5027` → `5029`.
The history is already prepared, so skip all of this (except `5022`, `5025`, `5026`) and start directly from `5089`.
