#!/bin/bash
# usage: table.sh label python tree
for f in fanout_100.xlsx fanout_300.xlsx fanout_1k.xlsx fanout_30k.xlsx table_2000000.xlsx laughs.xlsx far_cell.xls sst_fanout_20k.xls blanks_4000.xls sst_table_1m.xls; do
  echo "$1 $f $(AIDK=$3 $2 probe.py $2 files/$f 1200)"
done
