import os
import shutil
import stat
import sys
from pathlib import Path

import pandas as pd
import pytest
from pyam import IamDataFrame
from pyam.utils import IAMC_IDX

from nomenclature import DataStructureDefinition, RegionAggregationMapping
from nomenclature.code import RegionCode
from nomenclature.codelist import RegionCodeList, VariableCodeList
from nomenclature.processor import RegionProcessor

here = Path(__file__).parent
TEST_DATA_DIR = here / "data"


TEST_DF = pd.DataFrame(
    [
        ["model_a", "scen_a", "World", "Primary Energy", "EJ/yr", 1, 6.0],
        ["model_a", "scen_a", "World", "Primary Energy|Coal", "EJ/yr", 0.5, 3],
        ["model_a", "scen_b", "World", "Primary Energy", "EJ/yr", 2, 7],
    ],
    columns=IAMC_IDX + [2005, 2010],
)


@pytest.fixture(scope="session")
def simple_definition():
    yield DataStructureDefinition(
        TEST_DATA_DIR / "data_structure_definition" / "validation_nc"
    )


@pytest.fixture(scope="session")
def extras_definition():
    yield DataStructureDefinition(
        TEST_DATA_DIR / "data_structure_definition" / "extras_nc"
    )


@pytest.fixture(scope="function")
def simple_df():
    df = IamDataFrame(TEST_DF)
    add_meta(df)
    yield df


def add_meta(df):
    """Add simple meta indicators"""
    if len(df.index) == 1:
        df.set_meta([1.0], "number")
        df.set_meta(["foo"], "string")
    if len(df.index) == 2:
        df.set_meta([1.0, 2.0], "number")
        df.set_meta(["foo", "bar"], "string")


def remove_readonly(func, path, excinfo):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def clean_up_external_repos(repos):
    # Clean up the external repo
    for repository in repos.values():
        if repository.local_path.exists():
            if sys.version_info >= (3, 12):
                shutil.rmtree(repository.local_path, onexc=remove_readonly)
            else:
                shutil.rmtree(repository.local_path, onerror=remove_readonly)


@pytest.fixture
def region_codelist_with_countries():
    """RegionCodeList where each native region target name has countries assigned."""
    return RegionCodeList(
        name="region",
        mapping={
            "alternative_name_a": RegionCode(
                name="alternative_name_a", countries=["Germany", "France"]
            ),
            "alternative_name_b": RegionCode(
                name="alternative_name_b", countries=["China"]
            ),
            "region_c": RegionCode(name="region_c", countries=["Japan"]),
            "common_region_1": RegionCode(name="common_region_1"),
            "common_region_2": RegionCode(name="common_region_2"),
            **{c: RegionCode(name=c) for c in ["Germany", "France", "China", "Japan"]},
        },
    )


@pytest.fixture
def region_processor_with_countries(region_codelist_with_countries):
    """RegionProcessor with a mapping where each native region target name has countries assigned."""
    mapping = RegionAggregationMapping.from_file(
        TEST_DATA_DIR
        / "region_processing"
        / "region_aggregation"
        / "working_mapping.yaml"
    )
    return RegionProcessor(
        mappings={"model_a": mapping},
        region_codelist=region_codelist_with_countries,
        variable_codelist=VariableCodeList(name="variable"),
    )
