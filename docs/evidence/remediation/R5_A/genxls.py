import sys, os, xlwt
d = sys.argv[1]
# X4: header + one far cell -> xlrd pads every row to ncols
wb = xlwt.Workbook(); ws = wb.add_sheet("S")
ws.write(0, 0, "h"); ws.write(65535, 255, 1)
wb.save(f"{d}/far_cell.xls")
# X5: SST fan-out: one 32767-char string referenced from many cells
wb = xlwt.Workbook(); ws = wb.add_sheet("S")
ws.write(0, 0, "h")
long = "A" * 32767
for r in range(1, 20001):
    ws.write(r, 0, long)
wb.save(f"{d}/sst_fanout_20k.xls")
for n in ("far_cell", "sst_fanout_20k"):
    print(n, os.path.getsize(f"{d}/{n}.xls"))
