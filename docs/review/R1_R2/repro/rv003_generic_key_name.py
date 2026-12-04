"""RV-003. A personal name under a key the token list does not treat as
personal is copied into the default statistics section.

Oracle: the synthetic name must not appear. A key such as email is redacted;
arabic_name is not a listed token, and the value matches neither the e-mail
nor the phone pattern.
"""

from __future__ import annotations

import json

import aidatasetkit
from aidatasetkit.evidence.context_builder import build_analytical_context


def main() -> None:
    name = "لينا أحمد"
    context = build_analytical_context(statistics={"arabic_name": name, "mean": 3.5})
    text = json.dumps(context.sections["statistics"].to_dict(), ensure_ascii=False)
    print("aidatasetkit", aidatasetkit.__file__)
    print("expected", "name absent; mean kept")
    print("observed_name_present", name in text)
    print("observed_mean_present", "3.5" in text)
    print("observed_payload", context.sections["statistics"].payload)


if __name__ == "__main__":
    main()
