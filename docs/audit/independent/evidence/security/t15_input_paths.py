# Input path handling (positive + observations): device symlink, FIFO, directory, str path, symlink to a regular file.
import sys, os
sys.path.insert(0, os.getcwd())
from common import *
from pathlib import Path
from aidatasetkit.ingestion.loader import load_table
F=Path(os.getcwd())/'_fixtures'
z=F/'zero.csv'; z.unlink(missing_ok=True); os.symlink('/dev/zero', z)
attempt('symlink -> /dev/zero (.csv)', lambda: load_table(z).frame.shape); z.unlink()
fifo=F/'pipe.csv'; fifo.unlink(missing_ok=True); os.mkfifo(fifo)
attempt('FIFO .csv', lambda: load_table(fifo).frame.shape); fifo.unlink()
d=F/'dir.csv'; d.mkdir(exist_ok=True)
attempt('directory named .csv', lambda: load_table(d).frame.shape); d.rmdir()
real=F/'real.csv'; real.write_text('a,b\n1,2\n')
attempt('str path', lambda: load_table(str(real)).frame.shape)
s=F/'link.csv'; s.unlink(missing_ok=True); os.symlink(real, s)
attempt('symlink -> regular file (followed; caller chose path)', lambda: load_table(s).frame.shape)
s.unlink(); real.unlink()
