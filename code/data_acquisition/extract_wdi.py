"""Extract WDI observations from the bulk workbook, using explicit cell references and sequential implicit references.
Dates follow sheet header rather than positional list indices. Outputs source-observed data only.
"""
from zipfile import ZipFile
from lxml import etree as ET
from pathlib import Path
import re, csv
INPUT=Path(__import__('os').environ.get('WDI_BULK_XLSX', str((Path(__file__).resolve().parents[2] / 'data' / 'raw')/'WDIEXCEL.xlsx')))
OUTPUT=(Path(__file__).resolve().parents[2] / 'output' / 'analysis')/'data'/'wdi_indicators_2000_2024.csv'
want={'NY.GDP.PCAP.KD','NE.CON.PRVT.PC.KD','SI.POV.GINI','SP.URB.TOTL.IN.ZS','SL.EMP.SELF.ZS','NV.AGR.TOTL.ZS','NY.GDP.PCAP.PP.KD','FP.CPI.TOTL.ZG'}
ns='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
def ix(ref):
 s=re.match(r'^([A-Z]+)',ref).group(1); v=0
 for c in s:v=v*26+ord(c)-64
 return v-1
with ZipFile(INPUT) as z:
 strings=[]
 with z.open('xl/sharedStrings.xml') as f:
  for _, el in ET.iterparse(f,events=('end',),tag=ns+'si'):
   strings.append(''.join(el.itertext()))
   el.clear()
 def val(el):
  v=el.find(ns+'v'); return (strings[int(v.text)] if el.get('t')=='s' else v.text) if v is not None and v.text is not None else None
 header={}
 n=0
 with open(OUTPUT,'w',newline='') as fp:
  w=csv.writer(fp);w.writerow(['country_name','code','indicator_name','indicator_code','year','value'])
  with z.open('xl/worksheets/sheet1.xml') as sf:
   for _, row in ET.iterparse(sf,events=('end',),tag=ns+'row'):
    cells={}; ci=-1
    for el in row.findall(ns+'c'):
     ref=el.get('r')
     ci=ix(ref) if ref else ci+1
     cells[ci]=val(el)
    if not header:
     header={j:int(float(s)) for j,s in cells.items() if s and str(s).strip().isdigit() and 1990<=int(float(s))<=2030}
     print('header dates',min(header.values()) if header else None,max(header.values()) if header else None,'2021col', [k for k,v in header.items() if v==2021])
    elif cells.get(3) in want:
     for col,yr in header.items():
      if not 2000<=yr<=2024:continue
      s=cells.get(col)
      if s in (None,''):continue
      try: vv=float(s)
      except (TypeError,ValueError):continue
      w.writerow([cells.get(i) for i in range(4)]+[yr,vv]);n+=1
    row.clear()
    while row.getprevious() is not None:del row.getparent()[0]
print('wrote',n,'to',OUTPUT)
