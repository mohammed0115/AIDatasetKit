"""Context-builder and JSON identity. Synthetic keys only."""
import aidatasetkit

print("FILE", aidatasetkit.__file__)
from aidatasetkit.evidence.context_builder import scrub_evidence

try:
    print("SCRUB", scrub_evidence({1: "a", "1": "b"}, {}))
except Exception as error:
    print("SCRUB", type(error).__name__, str(error).splitlines()[0][:220])

try:
    from aidatasetkit.core.serialization import canonical_json
except ImportError:
    from aidatasetkit.evidence.serialization import canonical_json

print("JSON", canonical_json({"note": "ok\x1b\u202eمجموعة"}))
