"""The LLM extraction jobs of this source, by name, as `muon extract bulbapedia JOB` runs them.

Features 5 and 8 to 10 of the LLM ingestion work register their jobs here.
"""

from collections.abc import Mapping

from muon.ingestion.llm_extraction.job import JobFactory

JOBS: Mapping[str, JobFactory] = {}
