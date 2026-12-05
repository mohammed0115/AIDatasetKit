"""ADK-13: DomainRule is part of the public API."""

from __future__ import annotations

import pandas as pd


def test_domain_rule_is_exported_from_profiling_and_the_package():
    import aidatasetkit
    from aidatasetkit.profiling import DomainRule
    from aidatasetkit.profiling.context import DomainRule as Original

    assert DomainRule is Original
    assert aidatasetkit.DomainRule is Original
    assert "DomainRule" in aidatasetkit.__all__
    assert "DomainRule" in dir(aidatasetkit)


def test_the_exported_rule_drives_the_quality_check():
    from aidatasetkit import DomainRule
    from aidatasetkit.profiling import DataQualityInspector

    frame = pd.DataFrame({"share": [0.1, 0.5, 1.5, 0.2]})
    report = DataQualityInspector().inspect(
        frame, domain_rules=[DomainRule("share", minimum=0.0, maximum=1.0)]
    )
    (issue,) = report.by_code("domain_rule_violation")
    assert issue.details["invalid_count"] == 1
