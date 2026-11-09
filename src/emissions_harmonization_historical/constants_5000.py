"""
Constants for use in the 5000 notebooks

These are a way of ensuring that shared ideas are consistent across notebooks
and identifying the processing
that was done to create different data
as we update our processing steps.
If you update the way something is done
and want to avoid overwriting your old data,
just update the ID in here
(because then the data will be written to a different file).
There are much more sophisticated ways this could be done,
but they also require more effort :)
"""

from pathlib import Path

from pandas_openscm.db import (
    CSVDataBackend,
    CSVIndexBackend,
    FeatherDataBackend,
    FeatherIndexBackend,
    OpenSCMDB,
)

MARKERS = (
    # (model, scenario, ScenarioMIP name, final_version)
    ("REMIND-MAgPIE 3.5-4.11", "SSP1 - Very Low Emissions", "vl", 5),
    ("AIM 3.0", "SSP2 - Low Overshoot_a", "ln", 25),
    ("MESSAGEix-GLOBIOM-GAINS 2.1-M-R12", "SSP2 - Low Emissions", "l", 24),
    ("COFFEE 1.6", "SSP2 - Medium-Low Emissions", "ml", 14),
    ("IMAGE 3.4", "SSP2 - Medium Emissions", "m", 29),
    ("WITCH 6.0", "SSP5 - Medium-Low Emissions_a", "hl", 34),
    ("GCAM 8s", "SSP3 - High Emissions", "h", 3),
)

MARKERS_BY_SCENARIOMIP_NAME = {
    scenariomip_name: {
        "model": model,
        "scenario": scenario,
        "version": version,
    }
    for model, scenario, scenariomip_name, version in MARKERS
}

# Chosen to match the CMIP experiment ID
HISTORY_SCENARIO_NAME = "historical"

REPO_ROOT = Path(__file__).parents[2]
DATA_ROOT = REPO_ROOT / "data"

# ID for processing CEDS data from CMIP
CEDS_CMIP_PROCESSING_ID = "0001"
CEDS_CMIP_PROCESSED_DIR = DATA_ROOT / "processed" / "ceds-cmip" / CEDS_CMIP_PROCESSING_ID
CEDS_CMIP_PROCESSED_DB = OpenSCMDB(
    db_dir=CEDS_CMIP_PROCESSED_DIR / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)


CEDS_VERSION_ID = "v_2025_03_18"

# ID for the CEDS processing step
# CEDS_PROCESSING_ID = "0001"
# Moved to portable OpenSCMDB
CEDS_PROCESSING_ID = "0002"
# Updated Aircraft handling
CEDS_PROCESSING_ID = "0003"
CEDS_PROCESSING_ID = "202511040855"
# Remove srb_ksv aggregation
CEDS_PROCESSING_ID = "202511261223"

CEDS_TOP_LEVEL_RAW_PATH = DATA_ROOT / "raw" / "ceds"
CEDS_RAW_PATH = CEDS_TOP_LEVEL_RAW_PATH / CEDS_VERSION_ID

# Database into which the processed CEDS data is saved
CEDS_PROCESSED_DB = OpenSCMDB(
    db_dir=DATA_ROOT / "processed" / "ceds" / CEDS_PROCESSING_ID / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

GFED4_INTERIM_OUTPUT_DIR = DATA_ROOT / "interim" / "gfed4"

# ID for the GFED4 processing step
# GFED4_PROCESSING_ID = "0001"
# # Fix a bug in regridding handling
# GFED4_PROCESSING_ID = "0002"
# Split into multiple steps now

# ID for the GFED4 annual sum step
GFED4_ANNUAL_SUM_ID = "202511040855"
GFED4_ANNUAL_SUM_OUTPUT_DIR = GFED4_INTERIM_OUTPUT_DIR / GFED4_ANNUAL_SUM_ID

# ID for the GFED4 regridding, smoothing and extension step
GFED4_REGRIDDING_SMOOTHING_EXTENSION_ID = "_".join([GFED4_ANNUAL_SUM_ID, "0001"])
GFED4_REGRIDDING_SMOOTHING_EXTENSION_OUTPUT_DIR = GFED4_INTERIM_OUTPUT_DIR / GFED4_REGRIDDING_SMOOTHING_EXTENSION_ID

GFED4_SPLIT_INTO_SPECIES_AND_COUNTRIES_ID = "_".join(
    [
        GFED4_ANNUAL_SUM_ID,
        GFED4_REGRIDDING_SMOOTHING_EXTENSION_ID,
        # "0001",
        # Moved to portable OpenSCMDB
        "0002",
    ]
)

GFED4_TOP_LEVEL_RAW_PATH = DATA_ROOT / "raw" / "gfed4"
GFED4_RAW_PATH = GFED4_TOP_LEVEL_RAW_PATH

# Database into which the processed GFED4 data is saved
GFED4_PROCESSED_DB = OpenSCMDB(
    db_dir=DATA_ROOT / "processed" / "gfed4" / GFED4_SPLIT_INTO_SPECIES_AND_COUNTRIES_ID / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

BB4CMIP7_INTERIM_OUTPUT_DIR = DATA_ROOT / "interim" / "bb4cmip7"

# ID for the processing to annual, sectoral emissions
# BB4CMIP7_ANNUAL_SECTORAL_COUNTRY_ID = "0001"
# Process all the way back to 1750
BB4CMIP7_ANNUAL_SECTORAL_COUNTRY_ID = "0002"
BB4CMIP7_ANNUAL_SECTORAL_COUNTRY_ID = "202511040855"
BB4CMIP7_ANNUAL_SECTORAL_COUNTRY_OUTPUT_DIR = BB4CMIP7_INTERIM_OUTPUT_DIR / BB4CMIP7_ANNUAL_SECTORAL_COUNTRY_ID

# ID for formatting BB4CMIP7 data into the required format
# BB4CMIP7_FORMATTING_ID = "0001"
# Moved to portable OpenSCMDB
BB4CMIP7_FORMATTING_ID = "0002"
# Update after investigation of Annika in https://github.com/iiasa/emissions_harmonization_historical/pull/110/files
# ... not because of content changes, but because the current version was produced on that branch
# Add renaming of kosovo
BB4CMIP7_FORMATTING_ID = "202512032146"

# Database into which the processed BB4CMIP7 data is saved
BB4CMIP7_PROCESSED_DIR = DATA_ROOT / "processed" / "bb4cmip7" / BB4CMIP7_FORMATTING_ID
BB4CMIP7_PROCESSED_DB = OpenSCMDB(
    db_dir=BB4CMIP7_PROCESSED_DIR / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

# ID for including other modifications that affect
# the creation of historical emissions dataset for gridding
# Gcages CDR split
MOD_HISTORY_FOR_GRIDDING_ID = "202512021030"
# GCEM
MOD_HISTORY_FOR_GRIDDING_ID = "202611051220_ssp2-com-cmip7"

# Commit from https://github.com/IAMconsortium/common-definitions
# COMMON_DEFINITIONS_COMMIT = get_latest_commit_hash(
#     "IAMconsortium", "common-definitions", fallback_commit="cc69ed0a415a63c7ce7372d5a36c088d9cbee055"
# )
# Hard-code to ensure stability
COMMON_DEFINITIONS_COMMIT = "7e32405ade790677a6022ff498395bff00d9792d"
COMMON_DEFINITIONS_PATH = REPO_ROOT / "common-definitions"


REGION_MAPPING_FILE = (
    DATA_ROOT
    / "processed"
    / "region-mapping"
    / COMMON_DEFINITIONS_COMMIT
    / f"region-mapping_{COMMON_DEFINITIONS_COMMIT}.csv"
)

REGION_MAPPING_PATH = DATA_ROOT / "processed" / "region-mapping" / COMMON_DEFINITIONS_COMMIT

# ID for the creation of a historical emissions dataset for gridding
# CREATE_HISTORY_FOR_GRIDDING_ID = "0001"
# Update to make the smoothing consistent with CMIP7
# CREATE_HISTORY_FOR_GRIDDING_ID = "0002"
# Update to use BB4CMIP7 data
CREATE_HISTORY_FOR_GRIDDING_ID = "_".join(
    [
        CEDS_PROCESSING_ID,
        BB4CMIP7_ANNUAL_SECTORAL_COUNTRY_ID,
        BB4CMIP7_FORMATTING_ID,
        MOD_HISTORY_FOR_GRIDDING_ID,
        COMMON_DEFINITIONS_COMMIT,
    ]
)

COUNTRY_LEVEL_HISTORY = DATA_ROOT / "processed" / f"country-history_{CREATE_HISTORY_FOR_GRIDDING_ID}.csv"

GCB_VERSION = "2024v1.0"

# ID for the GCB processing step
# GCB_PROCESSING_ID = "0001"
# Moved to portable OpenSCMDB
GCB_PROCESSING_ID = "0002"
GCB_PROCESSING_ID = "202511040855"

GCB_RAW_PATH = DATA_ROOT / "raw" / "gcb" / GCB_VERSION

# Database into which the processed GCB data is saved
GCB_PROCESSED_DB = OpenSCMDB(
    db_dir=DATA_ROOT / "processed" / "gcb" / GCB_PROCESSING_ID / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

WMO_2022_RAW_PATH = DATA_ROOT / "raw" / "wmo-2022"

# ID for the WMO 2022 processing step
# WMO_2022_PROCESSING_ID = "0001"
# # Fix negative values in smoothing
# WMO_2022_PROCESSING_ID = "0002"
# Moved to portable OpenSCMDB
WMO_2022_PROCESSING_ID = "0003"
WMO_2022_PROCESSING_ID = "202511040855"
# Switch to using CMIP7 recommended inverse emissions
WMO_2022_PROCESSING_ID = "202512071232"

WMO_2022_PROCESSED_DB = OpenSCMDB(
    db_dir=DATA_ROOT / "processed" / "wmo-2022" / WMO_2022_PROCESSING_ID / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

VELDERS_ET_AL_2022_RAW_PATH = DATA_ROOT / "raw" / "velders-et-al-2022"

# ID for the Velders et al. 2022 processing step
# VELDERS_ET_AL_2022_PROCESSING_ID = "0001"
# Moved to portable OpenSCMDB
VELDERS_ET_AL_2022_PROCESSING_ID = "0002"
# Add all Velders scenarios
VELDERS_ET_AL_2022_PROCESSING_ID = "202511040855"

VELDERS_ET_AL_2022_PROCESSED_DB = OpenSCMDB(
    db_dir=DATA_ROOT / "processed" / "velders-et-al-2022" / VELDERS_ET_AL_2022_PROCESSING_ID / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

ADAM_ET_AL_2024_RAW_PATH = DATA_ROOT / "raw" / "adam-et-al-2024"

# ID for the adam et al. 2024 processing step
# ADAM_ET_AL_2024_PROCESSING_ID = "0001"
# Moved to portable OpenSCMDB
ADAM_ET_AL_2024_PROCESSING_ID = "202511040855"

ADAM_ET_AL_2024_PROCESSED_DB = OpenSCMDB(
    db_dir=DATA_ROOT / "processed" / "adam-et-al-2024" / ADAM_ET_AL_2024_PROCESSING_ID / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

CMIP7_GHG_VERSION_ID = "CR-CMIP-1-0-0"
CMIP7_GHG_PUB_DATE = "v20250228"

CMIP7_GHG_RAW_PATH = DATA_ROOT / "raw" / "cmip7-ghgs" / CMIP7_GHG_VERSION_ID

# ID for the CMIP7 GHG processing step
# CMIP7_GHG_PROCESSING_ID = "0001"
# Moved to portable OpenSCMDB
CMIP7_GHG_PROCESSING_ID = "0002"

CMIP7_GHG_PROCESSED_DIR = DATA_ROOT / "processed" / "cmip7-ghgs" / CMIP7_GHG_PROCESSING_ID
CMIP7_GHG_PROCESSED_DB = OpenSCMDB(
    db_dir=CMIP7_GHG_PROCESSED_DIR / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

# ID for creating history for the global workflow
CREATE_HISTORY_FOR_GLOBAL_WORKFLOW_ID = "_".join(
    [
        GCB_PROCESSING_ID,
        WMO_2022_PROCESSING_ID,
        VELDERS_ET_AL_2022_PROCESSING_ID,
        ADAM_ET_AL_2024_PROCESSING_ID,
        CMIP7_GHG_PROCESSING_ID,
        # "0001",
        # Moved to portable OpenSCMDB
        "0002",
    ]
)

RCMIP_VERSION_ID = "v5.1.0"

RCMIP_RAW_PATH = DATA_ROOT / "raw" / "rcmip" / RCMIP_VERSION_ID

# ID for the CMIP7 GHG processing step
# RCMIP_PROCESSING_ID = "0001"
# Moved to portable OpenSCMDB
RCMIP_PROCESSING_ID = "202511040855"

RCMIP_PROCESSED_DIR = DATA_ROOT / "processed" / "rcmip" / RCMIP_PROCESSING_ID
RCMIP_PROCESSED_DB = OpenSCMDB(
    db_dir=RCMIP_PROCESSED_DIR / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)


# ID for the created history for harmonisation
HISTORY_FOR_HARMONISATION_ID = "_".join(
    [
        CREATE_HISTORY_FOR_GRIDDING_ID,
        CREATE_HISTORY_FOR_GLOBAL_WORKFLOW_ID,
    ]
)

# Directory in which the history for harmonisation information lives
# before being uploaded to zenodo
HISTORY_HARMONISATION_INTERIM_DIR = DATA_ROOT / "interim" / "history-for-harmonisation" / HISTORY_FOR_HARMONISATION_ID
# Directory in which the history for harmonisation information lives
# for use in the rest of the pipeline i.e. after being retrieved from Zenodo
HISTORY_HARMONISATION_DIR = DATA_ROOT / "processed" / "history-for-harmonisation" / HISTORY_FOR_HARMONISATION_ID

# ID of the Zenodo record that contains the harmonised historical emissions to use
HISTORY_ZENODO_RECORD_ID = "17845154"

# Database to hold historical emissions for harmonisation
HISTORY_HARMONISATION_DB = OpenSCMDB(
    db_dir=DATA_ROOT / "processed" / "history-for-harmonisation" / f"zenodo_{HISTORY_ZENODO_RECORD_ID}" / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)


# # ID for the scenario download step
DOWNLOAD_SCENARIOS_ID = "202603081555"
DOWNLOAD_SCENARIOS_ID = "202603251220"
DOWNLOAD_SCENARIOS_ID = "202611051220_ssp2-com-cmip7"
DOWNLOAD_SCENARIOS_ID = "202611061900_ssp2-com-cmip7"
DOWNLOAD_SCENARIOS_ID = "202611091400_ssp2-com-cmip7"

# Database into which raw scenarios are saved
RAW_SCENARIO_DB = OpenSCMDB(
    db_dir=DATA_ROOT / "raw" / "scenarios" / DOWNLOAD_SCENARIOS_ID / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

# ID for the pre-processing step
# PRE_PROCESSING_ID = "0001"
# Moved to portable OpenSCMDB
PRE_PROCESSING_ID = "0002"
# Various hacks to deal with issues in the 20250710 run
PRE_PROCESSING_ID = "0003"
# Upgrade to gcages which puts CDR in the Emissions tree
PRE_PROCESSING_ID = "0004"
# PRE_PROCESSING_ID = "0005"
PRE_PROCESSING_ID = "202512021030"
PRE_PROCESSING_ID = "202611051000"

# Database into which pre-processed scenarios are saved
PRE_PROCESSED_SCENARIO_DB = OpenSCMDB(
    db_dir=DATA_ROOT / "processed" / "pre-processed" / f"{DOWNLOAD_SCENARIOS_ID}_{PRE_PROCESSING_ID}" / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

# ID for the harmonisation step
# HARMONISATION_ID = "0001"
# Fixed up override passing
# HARMONISATION_ID = "0002"
# Moved to portable OpenSCMDB
HARMONISATION_ID = "202511040855"

HARMONISED_OUT_DIR = (
    DATA_ROOT
    / "processed"
    / "harmonised"
    / f"{DOWNLOAD_SCENARIOS_ID}_{PRE_PROCESSING_ID}_{HISTORY_FOR_HARMONISATION_ID}_{HARMONISATION_ID}"
)

# Database into which harmonised scenarios are saved
HARMONISED_SCENARIO_DB = OpenSCMDB(
    db_dir=HARMONISED_OUT_DIR / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

# ID for the infilling database creation step
# INFILLING_DB_CREATION_ID = "0001"
# Moved to portable OpenSCMDB
INFILLING_DB_CREATION_ID = "0002"
# Moved to using Velders' scenario for VL marker
INFILLING_DB_CREATION_ID = "202511040855"

# Directory in which the infilling DB lives
# before being uploaded to zenodo
INFILLING_DB_INTERIM_DIR = (
    DATA_ROOT
    / "interim"
    / "infilling-db"
    / f"{DOWNLOAD_SCENARIOS_ID}_{WMO_2022_PROCESSING_ID}_{HARMONISATION_ID}_{INFILLING_DB_CREATION_ID}"
)
INFILLING_DB_DIR = (
    DATA_ROOT
    / "processed"
    / "infilling-db"
    / f"{DOWNLOAD_SCENARIOS_ID}_{PRE_PROCESSING_ID}_{WMO_2022_PROCESSING_ID}_{HARMONISATION_ID}_{INFILLING_DB_CREATION_ID}"
)

# ID of the Zenodo record that contains the infilling database to use
INFILLING_DB_ZENODO_RECORD_ID = "17844114"

# Database into which infilled emissions are saved
INFILLING_DB = OpenSCMDB(
    db_dir=DATA_ROOT / "processed" / "infilling-db" / f"zenodo_{INFILLING_DB_ZENODO_RECORD_ID}" / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

# ID for the infilling step
# INFILLING_ID = "0001"
# Fixed a bug in how some Montreal gases were infilled
# (some had emissions that were becoming way too low in future).
# INFILLING_ID = "0002"
# Moved to portable OpenSCMDB
INFILLING_ID = "0003"
INFILLING_ID = "202511040855"
# Sensitivy cases used for exploring vl infilling options
# INFILLING_ID = "202511040855-vl-standard-infilling"
# INFILLING_ID = "202511040855-vl-5th-infilling"
# INFILLING_ID = "202511040855-vl-50th-infilling"
# Settle on using RSM closest for vl marker
INFILLING_ID = "202511202154"

INFILLED_OUT_DIR_ID = "_".join(
    [
        DOWNLOAD_SCENARIOS_ID,
        PRE_PROCESSING_ID,
        HISTORY_FOR_HARMONISATION_ID,
        HARMONISATION_ID,
        INFILLING_ID,
    ]
)

INFILLED_OUT_DIR = DATA_ROOT / "processed" / "infilled" / INFILLED_OUT_DIR_ID

# Infilled scenarios database
INFILLED_SCENARIOS_DB = OpenSCMDB(
    db_dir=INFILLED_OUT_DIR / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

# ID for the scenario extension step
# Moved to portable OpenSCMDB
EXTENSIONS_ID = "0001"

INFILLED_OUT_DIR_ID_WITH_EXTENSIONS = "_".join(
    [
        DOWNLOAD_SCENARIOS_ID,
        PRE_PROCESSING_ID,
        HISTORY_FOR_HARMONISATION_ID,
        HARMONISATION_ID,
        INFILLING_ID,
        EXTENSIONS_ID,
    ]
)

INFILLED_OUT_DIR_WITH_EXTENSIONS = DATA_ROOT / "processed" / "infilled" / INFILLED_OUT_DIR_ID_WITH_EXTENSIONS

# Final database for infilled data after extensions (1750-2100 for all, 1750-2500 for markers)
# This is written by 5190a_extension_pipeline.py and read by downstream notebooks
INFILLED_SCENARIOS_DB_EXTENSIONS = OpenSCMDB(
    db_dir=INFILLED_OUT_DIR_WITH_EXTENSIONS / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

# ID for the simple climate model running step
# SCM_RUNNING_ID = "0001"
# Moved to portable OpenSCMDB
SCM_RUNNING_ID = "0002"
SCM_RUNNING_ID = "202511040855"

SCM_OUT_DIR = (
    DATA_ROOT
    / "processed"
    / "scm-output"
    / "_".join(
        [
            DOWNLOAD_SCENARIOS_ID,
            PRE_PROCESSING_ID,
            HISTORY_FOR_HARMONISATION_ID,
            HARMONISATION_ID,
            INFILLING_ID,
            SCM_RUNNING_ID,
        ]
    )
)

# Database into which SCM output is saved
SCM_OUTPUT_DB = OpenSCMDB(
    db_dir=SCM_OUT_DIR / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

# ID for the scenario extension step
# Moved to portable OpenSCMDB
EXTENSIONS_ID = "0001"

EXTENSIONS_OUT_DIR = (
    DATA_ROOT
    / "processed"
    / "extension-output"
    / "_".join(
        [
            DOWNLOAD_SCENARIOS_ID,
            PRE_PROCESSING_ID,
            HISTORY_FOR_HARMONISATION_ID,
            HARMONISATION_ID,
            INFILLING_ID,
            EXTENSIONS_ID,
        ]
    )
)

# Database into which extensions output is saved
EXTENSIONS_OUTPUT_DB = OpenSCMDB(
    db_dir=EXTENSIONS_OUT_DIR / "db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)


# ID for the post-processing step
# POST_PROCESSING_ID = "0001"
# Moved to portable OpenSCMDB
POST_PROCESSING_ID = "202511040855"

POST_PROCESSING_DIR = (
    DATA_ROOT
    / "processed"
    / "post-processed"
    / "_".join(
        [
            DOWNLOAD_SCENARIOS_ID,
            PRE_PROCESSING_ID,
            HISTORY_FOR_HARMONISATION_ID,
            HARMONISATION_ID,
            INFILLING_ID,
            # SCM_RUNNING_ID,
            POST_PROCESSING_ID,
        ]
    )
)

# Databases intwo which post-processed output is saved.
# There are lots of these because each kind of data
# has slightly different axes,
# so we don't want to use the same ones.

POST_PROCESSED_METADATA_CATEGORIES_DB = OpenSCMDB(
    db_dir=POST_PROCESSING_DIR / "db-metadata-categories",
    backend_data=CSVDataBackend(),
    backend_index=CSVIndexBackend(),
)

POST_PROCESSED_METADATA_EXCEEDANCE_PROBABILITIES_DB = OpenSCMDB(
    db_dir=POST_PROCESSING_DIR / "db-metadata-exceedance-probabilities-db",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

POST_PROCESSED_METADATA_QUANTILE_DB = OpenSCMDB(
    db_dir=POST_PROCESSING_DIR / "db-metadata-quantile",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

POST_PROCESSED_METADATA_RUN_ID_DB = OpenSCMDB(
    db_dir=POST_PROCESSING_DIR / "db-metadata-run-id",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

POST_PROCESSED_TIMESERIES_DB = OpenSCMDB(
    db_dir=POST_PROCESSING_DIR / "db-timeseries",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

POST_PROCESSED_TIMESERIES_EXCEEDANCE_PROBABILITIES_DB = OpenSCMDB(
    db_dir=POST_PROCESSING_DIR / "db-timeseries-exceedance-probabilities",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

POST_PROCESSED_TIMESERIES_QUANTILE_DB = OpenSCMDB(
    db_dir=POST_PROCESSING_DIR / "db-timeseries-quantile",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

POST_PROCESSED_TIMESERIES_RUN_ID_DB = OpenSCMDB(
    db_dir=POST_PROCESSING_DIR / "db-timeseries-run-id",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)

AR6_LIKE_RUN_ID = "0001"
AR6_LIKE_DIR = DATA_ROOT / "processed" / "ar6-like" / AR6_LIKE_RUN_ID
AR6_LIKE_EMISSIONS_DB = OpenSCMDB(
    db_dir=AR6_LIKE_DIR / "emissions",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)
AR6_LIKE_SCM_OUTPUT_DB = OpenSCMDB(
    db_dir=AR6_LIKE_DIR / "scm-output",
    backend_data=FeatherDataBackend(),
    backend_index=FeatherIndexBackend(),
)
