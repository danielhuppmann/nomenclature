from pathlib import Path

import pandas as pd
import pytest
from conftest import clean_up_external_repos
from pyam import IamDataFrame, assert_iamframe_equal
from pyam.utils import IAMC_IDX

from nomenclature import DataStructureDefinition, RegionAggregationMapping
from nomenclature.code import RegionCode, VariableCode
from nomenclature.codelist import RegionCodeList, VariableCodeList
from nomenclature.processor import CountryProcessor, RegionProcessor

here = Path(__file__).parent
TEST_DATA_DIR = here / "data"
COUNTRY_TEST_DIR = TEST_DATA_DIR / "country_processing"
REGION_AGGREGATION_DIR = TEST_DATA_DIR / "region_processing" / "region_aggregation"


def _make_country_df(countries: list[str], value: float = 1.0) -> IamDataFrame:
    """Build a minimal IamDataFrame with one row per country."""
    return IamDataFrame(
        pd.DataFrame(
            [
                ["model_a", "scen_a", c, "Primary Energy", "EJ/yr", value, value]
                for c in countries
            ],
            columns=IAMC_IDX + [2005, 2010],
        )
    )


def test_country_simple_aggregation():
    """Test basic country aggregation across R5, R9, and R10."""

    # Create test data with countries
    test_df = IamDataFrame(
        pd.DataFrame(
            [
                ["model_a", "scen_a", "China", "Primary Energy", "EJ/yr", 10.0, 12.0],
                ["model_a", "scen_a", "India", "Primary Energy", "EJ/yr", 5.0, 6.0],
                ["model_a", "scen_a", "Japan", "Primary Energy", "EJ/yr", 3.0, 4.0],
                [
                    "model_a",
                    "scen_a",
                    "United States",
                    "Primary Energy",
                    "EJ/yr",
                    20.0,
                    22.0,
                ],
                ["model_a", "scen_a", "Germany", "Primary Energy", "EJ/yr", 2.0, 3.0],
                ["model_a", "scen_a", "Brazil", "Primary Energy", "EJ/yr", 4.0, 5.0],
            ],
            columns=IAMC_IDX + [2005, 2010],
        )
    )

    expected_values = {
        "OECD & EU (R5)": {2005: 25.0, 2010: 29.0},
        "Asia (R5)": {2005: 15.0, 2010: 18.0},
        "Latin America (R5)": {2005: 4.0, 2010: 5.0},
        "European Union (R9)": {2005: 2.0, 2010: 3.0},
        "USA (R9)": {2005: 20.0, 2010: 22.0},
        "Other OECD (R9)": {2005: 3.0, 2010: 4.0},
        "China (R9)": {2005: 10.0, 2010: 12.0},
        "India (R9)": {2005: 5.0, 2010: 6.0},
        "Latin America (R9)": {2005: 4.0, 2010: 5.0},
        "China+ (R10)": {2005: 10.0, 2010: 12.0},
        "Europe (R10)": {2005: 2.0, 2010: 3.0},
        "India+ (R10)": {2005: 5.0, 2010: 6.0},
        "Latin America (R10)": {2005: 4.0, 2010: 5.0},
        "North America (R10)": {2005: 20.0, 2010: 22.0},
        "Pacific OECD (R10)": {2005: 3.0, 2010: 4.0},
    }
    expected_aggregates = IamDataFrame(
        pd.DataFrame(
            [
                ["model_a", "scen_a", region, "Primary Energy", "EJ/yr", year, value]
                for region, values_by_year in expected_values.items()
                for year, value in values_by_year.items()
            ],
            columns=IAMC_IDX + ["year", "value"],
        )
    )

    dsd = DataStructureDefinition(COUNTRY_TEST_DIR / "all" / "definitions")
    try:
        # Load DSD and apply RegionProcessor
        processor = CountryProcessor.from_codelist(dsd=dsd, models=["model_a"])

        result = processor.apply(test_df)

        # Check that aggregated regions are present
        assert set(expected_values.keys()).issubset(set(result.region))

        # Check original countries are still present
        assert "China" in result.region
        assert "Japan" in result.region
        assert "Brazil" in result.region

        observed_aggregates = result.filter(region=list(expected_values))

        assert_iamframe_equal(observed_aggregates, expected_aggregates)
    finally:
        clean_up_external_repos(dsd.config.repositories)


def test_country_from_codelist_append_false_drops_countries():
    dsd = DataStructureDefinition(COUNTRY_TEST_DIR / "r5" / "definitions")

    try:
        df = _make_country_df(["China", "India"])
        for append in (True, False):
            processor = CountryProcessor.from_codelist(
                dsd=dsd, models=["model_a"], append=append
            )
            result = processor.apply(df)
            assert "Asia (R5)" in result.region
            assert ("China" in result.region) is append
    finally:
        clean_up_external_repos(dsd.config.repositories)


def test_country_skips_missing_hierarchy_levels(monkeypatch):
    """Test that hierarchy levels not present in the mapping are skipped."""

    dsd = DataStructureDefinition(COUNTRY_TEST_DIR / "r5" / "definitions")

    try:
        processor = CountryProcessor.from_codelist(dsd=dsd, models=["model_a"])
        result = processor.apply(_make_country_df(["China", "India"]))

        assert "Asia (R5)" in result.region
        assert "China (R9)" not in result.region
        assert "China+ (R10)" not in result.region
    finally:
        clean_up_external_repos(dsd.config.repositories)


def test_country_skip_unlisted_model():
    """Test that models not in the configured list are passed through unchanged."""

    test_df = IamDataFrame(
        pd.DataFrame(
            [
                ["model_b", "scen_a", "China", "Primary Energy", "EJ/yr", 10.0, 12.0],
                ["model_b", "scen_a", "India", "Primary Energy", "EJ/yr", 5.0, 6.0],
            ],
            columns=IAMC_IDX + [2005, 2010],
        )
    )

    dsd = DataStructureDefinition(COUNTRY_TEST_DIR / "all" / "definitions")
    try:
        processor = CountryProcessor.from_codelist(dsd=dsd, models=["model_a"])

        # model_b is not in the processor configuration, should return unchanged
        result = processor.apply(test_df)
        assert_iamframe_equal(result, test_df)
    finally:
        clean_up_external_repos(dsd.config.repositories)


def test_country_from_definition_no_models():
    """Test that from_definition raises error when no models are configured."""

    # Create a minimal DSD without country processor configuration
    dsd = DataStructureDefinition(COUNTRY_TEST_DIR / "all" / "definitions")

    try:
        # Override the processor configuration to be empty
        dsd.config.processor.country = []

        with pytest.raises(
            ValueError, match="No models configured for country processor"
        ):
            CountryProcessor.from_codelist(dsd=dsd, models=[])
    finally:
        clean_up_external_repos(dsd.config.repositories)


@pytest.mark.parametrize("append", [True, False])
def test_country_processor_from_processor(region_processor_with_countries, append):
    obs = CountryProcessor.from_processor(
        region_processor_with_countries, "model_a", append=append
    )
    mapping = obs.mappings["model_a"]

    countries = ["Germany", "France", "China", "Japan"]
    assert [r.name for r in mapping.native_regions] == (countries if append else [])
    assert mapping.exclude_regions == ([] if append else countries)
    assert {r.name: r.constituent_regions for r in mapping.common_regions} == {
        "alternative_name_a": ["Germany", "France"],
        "alternative_name_b": ["China"],
        "region_c": ["Japan"],
    }


@pytest.mark.parametrize("append", [True, False])
def test_country_processor_from_processor_apply(
    region_processor_with_countries, append
):
    countries = [["Germany", 1.0, 2.0], ["France", 3.0, 4.0]]
    countries += [["China", 5.0, 6.0], ["Japan", 7.0, 8.0]]
    aggregates = [
        ["alternative_name_a", 4.0, 6.0],
        ["alternative_name_b", 5.0, 6.0],
        ["region_c", 7.0, 8.0],
    ]
    meta = {
        "model": "model_a",
        "scenario": "scenario_a",
        "variable": "Primary Energy",
        "unit": "EJ/yr",
    }
    df = IamDataFrame(pd.DataFrame(countries, columns=["region", 2005, 2010]), **meta)
    processor = RegionProcessor(
        mappings=region_processor_with_countries.mappings,
        region_codelist=region_processor_with_countries.region_codelist,
        variable_codelist=VariableCodeList(
            name="variable",
            mapping={
                "Primary Energy": VariableCode(name="Primary Energy", unit="EJ/yr")
            },
        ),
    )
    obs = CountryProcessor.from_processor(processor, "model_a", append=append).apply(df)
    exp = IamDataFrame(
        pd.DataFrame(
            aggregates + (countries if append else []), columns=["region", 2005, 2010]
        ),
        **meta,
    )
    assert_iamframe_equal(obs, exp)


def test_country_processor_from_processor_unknown_model(
    region_processor_with_countries,
):
    with pytest.raises(ValueError, match="No region aggregation mapping.*'unknown'"):
        CountryProcessor.from_processor(
            region_processor_with_countries, ["model_a", "unknown"]
        )


def test_country_processor_from_processor_region_without_countries_raises():
    mapping = RegionAggregationMapping.from_file(
        REGION_AGGREGATION_DIR / "working_mapping.yaml"
    )
    codelist = RegionCodeList(
        name="region",
        mapping={
            "alternative_name_a": RegionCode(
                name="alternative_name_a", countries=["Germany"]
            ),
            "alternative_name_b": RegionCode(name="alternative_name_b"),
            "region_c": RegionCode(name="region_c"),
            "common_region_1": RegionCode(name="common_region_1"),
            "common_region_2": RegionCode(name="common_region_2"),
        },
    )
    region_processor = RegionProcessor(
        mappings={"model_a": mapping},
        region_codelist=codelist,
        variable_codelist=VariableCodeList(name="variable"),
    )

    with pytest.raises(
        ValueError, match="No countries defined for native region 'alternative_name_b'"
    ):
        CountryProcessor.from_processor(region_processor, "model_a")
