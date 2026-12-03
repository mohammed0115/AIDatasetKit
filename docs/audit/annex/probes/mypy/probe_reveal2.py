import pandas as pd
from typing import Any, Hashable
def f(frame: pd.DataFrame, column: Hashable, value: Any) -> None:
    s = frame[column]
    reveal_type(s > value)
    reveal_type(s != value)
    reveal_type(s == value)
