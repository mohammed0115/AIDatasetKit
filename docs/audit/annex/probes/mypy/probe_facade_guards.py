import pandas as pd
from aidatasetkit.facade.facade import AIDataFacade
from aidatasetkit.core.exceptions import WorkflowStateError
calls = {
 "profile": lambda f: f.profile(), "statistics": lambda f: f.statistics(), "check_quality": lambda f: f.check_quality(),
 "prepare": lambda f: f.prepare(), "compare_models": lambda f: f.compare_models(), "train": lambda f: f.train(),
 "evaluate_final": lambda f: f.evaluate_final(), "predict_test": lambda f: f.predict_test(), "cluster": lambda f: f.cluster("kmeans"),
}
df = pd.DataFrame({"x": [1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 3, "y": [0, 1] * 15})
for label, make, load in [("supervised-unloaded", lambda: AIDataFacade(target="y"), False),
                          ("clustering-unloaded", lambda: AIDataFacade(task="clustering"), False),
                          ("supervised-loaded-no-test", lambda: AIDataFacade(target="y"), True)]:
    for name, fn in calls.items():
        f = make()
        if load: f.load(df)
        try:
            fn(f); out = "ok"
        except WorkflowStateError as e: out = "WorkflowStateError"
        except AttributeError as e: out = f"AttributeError(api name?) {e}"
        except Exception as e: out = f"OTHER {type(e).__name__}: {str(e)[:80]}"
        print(f"{label:28s} {name:15s} {out}")
