"""Deprecated import path, use
``ais_bench.benchmark.utils.postprocess.model_postprocessors`` instead.

The implementation used to be duplicated here, so a fix applied to one copy
silently left the other one broken depending on the import order. Keep this
module as a thin re-export so both paths always behave the same.
"""

from ais_bench.benchmark.utils.logging.logger import AISLogger
from ais_bench.benchmark.utils.postprocess.model_postprocessors import (  # noqa: F401
    extract_non_reasoning_content,
)

logger = AISLogger()
logger.warning(
    "ais_bench.benchmark.utils.model_postprocessors is deprecated, please use "
    "ais_bench.benchmark.utils.postprocess.model_postprocessors instead."
)
