from aidatasetkit.segmentation.api import percentile_ranks
import aidatasetkit.segmentation as seg
print("exported from aidatasetkit.segmentation:", "percentile_ranks" in getattr(seg, "__all__", []))
for m in ("average", "dense", "ordinal", "first"):
    try:
        print(m, percentile_ranks([3.0, 1.0, 3.0, 2.0], method=m))
    except Exception as e:
        print(m, "->", type(e).__name__, e)
