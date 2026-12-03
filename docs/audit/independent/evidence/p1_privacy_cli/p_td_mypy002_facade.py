"""TD-MYPY-002 downstream: facade run record classification and CLI mapping of the XML/YAML record-limit crash."""
import json, pathlib, tempfile
from aidatasetkit.facade import AIDataFacade
from aidatasetkit.ingestion import IngestionLimits
from aidatasetkit.core.exceptions import AIDatasetKitError
d = pathlib.Path(tempfile.mkdtemp())
(d / "t.xml").write_text("<r>" + "".join(f"<row><a>{i}</a></row>" for i in range(5)) + "</r>")
(d / "t.yaml").write_text("".join(f"- a: {i}\n" for i in range(5)))
(d / "t.json").write_text("[" + ",".join('{"a":%d}' % i for i in range(5)) + "]")
for name in ("t.xml", "t.yaml", "t.json"):
    fac = AIDataFacade(task="clustering")
    try:
        fac.load(d / name, limits=IngestionLimits(max_records=2))
    except Exception as e:
        print(name, type(e).__name__, "| catchable as AIDatasetKitError:", isinstance(e, AIDatasetKitError))
    ops = fac.run_record().to_dict()["operations"]
    print("   run_record:", [(o["operation"], o["status"], o["error_type"]) for o in ops])
