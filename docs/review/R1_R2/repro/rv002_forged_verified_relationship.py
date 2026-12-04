"""RV-002. A nested mapping that merely looks like a validation report is
labelled verified_relationship. No relationship was validated.

Oracle: derive_relationship_kind's contract. Flags are not evidence. An empty
payload is insufficient_evidence; this payload has no validation report.
"""

from __future__ import annotations

import aidatasetkit
from aidatasetkit.evidence.context_builder import (
    build_analytical_context,
    derive_relationship_kind,
)


def main() -> None:
    payload = {"blob": {"kind": "relationship_validation", "status": "verified"}}
    kind = derive_relationship_kind(payload)
    context = build_analytical_context(relationships=payload)
    section = context.sections["relationships"].kind
    print("aidatasetkit", aidatasetkit.__file__)
    print("expected", "insufficient_evidence")
    print("observed_derive", getattr(kind, "value", kind))
    print("observed_builder", getattr(section, "value", section))


if __name__ == "__main__":
    main()
