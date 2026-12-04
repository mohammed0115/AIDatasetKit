import sys, os, xlwt
d, rows = sys.argv[1], int(sys.argv[2])
wb = xlwt.Workbook(); ws = wb.add_sheet("S")
st = xlwt.easyxf("pattern: pattern solid;")
ws.write(0, 0, "h")
for r in range(1, rows):
    row = ws.row(r)
    for c in range(256):
        row.set_cell_blank(c, st)
wb.save(f"{d}/blanks_{rows}.xls")
print(os.path.getsize(f"{d}/blanks_{rows}.xls"))
