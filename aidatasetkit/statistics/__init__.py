"""Statistics: descriptive measures, moments, frequencies, and association.

The package is split by the *shape of the input* rather than by textbook chapter,
which is what keeps each part small and testable:

===========================  ===================================================
Input                        Entry point
===========================  ===================================================
one numeric sample           :class:`~aidatasetkit.statistics.engine.StatisticsEngine`
one sample of any type       :class:`~aidatasetkit.statistics.frequency.FrequencyTable`
two paired numeric samples   :func:`~aidatasetkit.statistics.bivariate.covariance`,
                             :func:`~aidatasetkit.statistics.bivariate.correlation`
a moment of any order        :mod:`aidatasetkit.statistics.moments`
===========================  ===================================================
"""

from aidatasetkit.statistics.bivariate import (
    CorrelationMethod,
    correlation,
    covariance,
)
from aidatasetkit.statistics.engine import (
    Center,
    DescriptiveSummary,
    Quartiles,
    StatisticsEngine,
)
from aidatasetkit.statistics.frequency import (
    FrequencyNanPolicy,
    FrequencySort,
    FrequencyTable,
)
from aidatasetkit.statistics.moments import (
    central_moment,
    moment_about,
    raw_moment,
)
from aidatasetkit.statistics.association import (
    CategoricalAssociationResult,
    categorical_association,
)
from aidatasetkit.statistics.comparison import (
    ComparisonTestResult,
    mann_whitney_u,
    ttest_independent,
)
from aidatasetkit.statistics.multivariate import (
    MultivariateSummary,
    multivariate_summary,
)
from aidatasetkit.statistics.eda_report import EdaReport, build_eda_report
from aidatasetkit.statistics.bootstrap import (
    BootstrapInterval,
    bootstrap_mean_interval,
    bootstrap_paired_interval,
)

__all__ = [
    "BootstrapInterval",
    "Center",
    "CategoricalAssociationResult",
    "ComparisonTestResult",
    "CorrelationMethod",
    "DescriptiveSummary",
    "EdaReport",
    "FrequencyNanPolicy",
    "FrequencySort",
    "FrequencyTable",
    "MultivariateSummary",
    "Quartiles",
    "StatisticsEngine",
    "bootstrap_mean_interval",
    "bootstrap_paired_interval",
    "build_eda_report",
    "categorical_association",
    "central_moment",
    "correlation",
    "covariance",
    "mann_whitney_u",
    "moment_about",
    "multivariate_summary",
    "raw_moment",
    "ttest_independent",
]
