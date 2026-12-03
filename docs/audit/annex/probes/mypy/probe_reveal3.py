import pandas as pd
def f(frame: pd.DataFrame) -> None:
    mask = pd.Series(True, index=frame.index)
    reveal_type(mask)
    c = frame["a"].isna()
    reveal_type(mask & c.astype(bool))
