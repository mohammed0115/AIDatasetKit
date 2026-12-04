"""Import-graph probe. One mode per process: core, transform, trends, shim."""
import sys

mode = sys.argv[1]


def mods() -> list[str]:
    return sorted(name for name in sys.modules if name.startswith("aidatasetkit"))


if mode == "core":
    import aidatasetkit.core.fingerprint as fingerprint

    print("FILE", fingerprint.__file__)
    print("MODS", " ".join(mods()))
elif mode == "transform":
    import aidatasetkit.transform

    print("FILE", aidatasetkit.transform.__file__)
    print("EVIDENCE", [name for name in mods() if ".evidence" in name or name.endswith("evidence")])
elif mode == "trends":
    import aidatasetkit.trends

    print("FILE", aidatasetkit.trends.__file__)
    print("EVIDENCE", [name for name in mods() if "evidence" in name])
elif mode == "shim":
    import aidatasetkit.evidence.fingerprint as old
    import aidatasetkit.core.fingerprint as new

    print("OLD", old.__file__)
    print("NEW", new.__file__)
    print("SAME", old is new)
    print("LOADED_INIT", "aidatasetkit.evidence" in sys.modules)
else:
    raise SystemExit("mode")
