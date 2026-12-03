import pandas as pd
from typing import Hashable
def f(frame: pd.DataFrame, column: Hashable) -> None:
    s = frame[column]
    reveal_type(s)
    reveal_type(s == 1)
    reveal_type((s == 1).fillna(False))
