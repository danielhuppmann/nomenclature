import logging
import re
from pathlib import Path

from pyam.utils import escape_regexp, to_list
from pydantic import validate_call

from nomenclature.countries import countries
from nomenclature.definition import DataStructureDefinition
from nomenclature.processor import RegionAggregationMapping, RegionProcessor
from nomenclature.processor.region import CommonRegion, NativeRegion

logger = logging.getLogger(__name__)

here = Path(__file__).parent.absolute()


class CountryProcessor(RegionProcessor):
    """A RegionProcessor configured for country-level aggregation.

    This is a convenience class that generates region aggregation mappings
    for hierarchies from the region codelist.
    """

    @classmethod
    @validate_call(config={"arbitrary_types_allowed": True})
    def from_codelist(
        cls,
        dsd: DataStructureDefinition,
        models: list[str],
        hierarchies: set[str] | None = None,
        skip_patterns: list[str] | None = None,
    ):
        """Create a processor for country-to-regional aggregation.

        This factory method generates region aggregation mappings on-the-fly by
        extracting regions with constituent countries matching the specified
        hierarchies from the region codelist.

        Parameters
        ----------
        dsd : DataStructureDefinition
            Project data structure definition containing region and variable codelists.
        models : list[str]
            Models for which to apply the aggregation.
        hierarchies : list[str]
            List of hierarchy values to match (e.g., ["R5", "R9", "R10"]).
            Regions with these exact hierarchy values will be used for aggregation.
        skip_patterns : list[str], optional
            Optional regex patterns to skip certain regions from aggregation.

        Returns
        -------
        CountryProcessor
            A CountryProcessor instance with generated mappings.

        Raises
        ------
            If regions with the specified hierarchies lack constituent country information.
        """
        if hierarchies is None:
            hierarchies = {"R5", "R9", "R10"}
        models = models or dsd.config.processor.country
        if not models:
            raise ValueError("No models configured for country processor")
        skip_patterns = ["Other (R*)"] + (skip_patterns or [])
        available_hierarchies = hierarchies & set(dsd.region.hierarchy)

        # Extract regional aggregates from codelist for given hierarchies
        regional_aggregates = {}
        for hierarchy in available_hierarchies:
            for region_code in dsd.region.filter(hierarchy=hierarchy).values():
                if skip_patterns and any(
                    re.match(escape_regexp(pattern), region_code.name)
                    for pattern in skip_patterns
                ):
                    continue
                if not region_code.countries:
                    raise ValueError(
                        f"List of constituent countries for region '{region_code.name}' "
                        "not found in codelist."
                    )
                if region_code.countries:
                    regional_aggregates[region_code.name] = region_code.countries

        if not regional_aggregates:
            logger.warning(
                f"No regional aggregates for hierarchies {hierarchies} found in "
                "region codelist."
            )

        # Get all countries from the codelist
        country_names = set(countries.names)
        all_countries_in_codelist = dsd.region.filter(name=country_names).values()

        # Create native regions for all countries (to keep them in output)
        native_regions = [
            NativeRegion(name=country.name) for country in all_countries_in_codelist
        ]

        # Create common regions for aggregation
        common_regions = [
            CommonRegion(name=region_name, constituent_regions=constituent_countries)
            for region_name, constituent_countries in regional_aggregates.items()
        ]

        # Create a mapping for all models
        mapping = RegionAggregationMapping(
            model=models,
            file=Path(__file__),
            native_regions=native_regions,
            common_regions=common_regions,
        )

        return cls(
            mappings={model: mapping for model in models},
            region_codelist=dsd.region,
            variable_codelist=dsd.variable,
        )

    @classmethod
    def from_processor(
        cls, processor: RegionProcessor, models: str | list[str]
    ) -> "CountryProcessor":
        """Create a CountryProcessor that aggregates countries to native regions

        For each model, every native region (using the name after renaming) becomes
        a common region in the new processor, which aggregates all countries
        assigned to that region in the region codelist. The region and variable
        codelists are taken from the given processor.

        Parameters
        ----------
        processor : RegionProcessor
            Processor with mappings for the given models.
        models : str or list of str
            Names of models with a mapping in `processor`.

        Returns
        -------
        CountryProcessor
            A processor with one mapping per model. Applied to country-level data,
            it returns only the aggregated native regions.

        Raises
        ------
        ValueError
            If a model has no mapping in `processor`, or any of its native
            regions has no countries assigned.
        """
        mappings: dict[str, RegionAggregationMapping] = {}
        for model in to_list(models):
            if model not in processor.mappings:
                raise ValueError(f"No region aggregation mapping for model '{model}'")

            common_regions: list[CommonRegion] = []
            exclude_regions: dict[str, None] = {}
            for region, region_countries in processor.get_native_region_country_mapping(
                model
            ).items():
                if not region_countries:
                    raise ValueError(
                        f"No countries defined for native region '{region}' "
                        f"of model '{model}'"
                    )
                common_regions.append(
                    CommonRegion(name=region, constituent_regions=region_countries)
                )
                exclude_regions.update(dict.fromkeys(region_countries))

            mappings[model] = RegionAggregationMapping(
                model=model,
                common_regions=common_regions,
                exclude_regions=list(exclude_regions),
            )

        return cls(
            mappings=mappings,
            region_codelist=processor.region_codelist,
            variable_codelist=processor.variable_codelist,
        )
