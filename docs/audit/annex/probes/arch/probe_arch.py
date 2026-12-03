import pandas as pd, inspect
from aidatasetkit.evidence import build_analytical_context
from aidatasetkit.evidence.context_types import ContextLimits
from aidatasetkit.core.exceptions import AIDatasetKitError
import aidatasetkit.trends as T
c=build_analytical_context(statistics={"x":"y"*900}, temporal={"t":"z"*1200}, visualization_plan={"charts":[1]}, limits=ContextLimits(3500))
d=c.to_dict(); print("O1", d["resource"], "actual", c.serialized_size_bytes(), [ (k,v["status"]) for k,v in d["sections"].items() if v["status"]!="absent"])
from aidatasetkit.facade import AIDataFacade
f=AIDataFacade(task="clustering")
print("agg sig", inspect.signature(T.aggregate_by_period))
from aidatasetkit.evidence.context_types import SectionStatus
c2=build_analytical_context(statistics={"x":"y"*900}, temporal={"t":"z"*1200}, visualization_plan={"charts":[1]}, section_status={"temporal":"omitted"}, limits=ContextLimits(3500))
print("O2 keep statistics, omit temporal ->", c2.serialized_size_bytes(), "<= 3500")
c3=build_analytical_context(statistics={"x":"y"*900}, temporal={"t":"z"*1200}, visualization_plan={"charts":[1]}, section_status={"statistics":"omitted"}, limits=ContextLimits(3500))
print("O3 omit statistics only ->", c3.serialized_size_bytes())
