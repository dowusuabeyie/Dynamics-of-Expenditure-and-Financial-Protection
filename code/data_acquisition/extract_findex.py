import zipfile, re, csv, xml.etree.ElementTree as ET
from pathlib import Path
p=str((Path(__file__).resolve().parents[2] / 'data' / 'raw')/'GlobalFindexDatabase2025.xlsx');out=(Path(__file__).resolve().parents[2] / 'output' / 'analysis')/'data';out.mkdir(exist_ok=True,parents=True)
ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
with zipfile.ZipFile(p) as z:
 root=ET.fromstring(z.read('xl/sharedStrings.xml'))
 ss=[''.join(t.text or '' for t in si.findall('.//m:t',ns)) for si in root.findall('m:si',ns)]
 def cells(row):
  d={}
  for c in row.findall('m:c',ns):
   a=c.get('r'); col=re.match(r'[A-Z]+',a).group()
   v=c.find('m:v',ns)
   if v is None:
    it=c.find('m:is',ns);val=''.join(t.text or '' for t in it.findall('.//m:t',ns)) if it is not None else None
   else:
    val=ss[int(v.text)] if c.get('t')=='s' else v.text
   d[col]=val
  return d
 def col_idx(col):
  n=0
  for x in col:n=n*26+ord(x)-64
  return n-1
 with z.open('xl/worksheets/sheet3.xml') as fp:
  series=[]
  for ev,el in ET.iterparse(fp,events=('end',)):
   if el.tag.endswith('}row'):
    d=cells(el); items=[v for k,v in sorted(d.items(),key=lambda kv:col_idx(kv[0]))]
    if len(items)>3:series.append(items)
    el.clear()
 print('SERIES',len(series),'KEY MATCH')
 for a in series:
  if len(a)>1 and any(k in str(a[1]).lower() for k in ['save','insurance','pension','emergency','account','borrow','resilien','financial worry']):
   print(repr(a[0]),repr(a[1])[:130])
 with z.open('xl/worksheets/sheet2.xml') as fp:
  header={};desc={};outrows=[];count=0
  targets=['countrynewwb','codewb','year','pop_adult','regionwb24_hi','incomegroupwb24','group','group2']
  # Select the all-adult series using the workbook headers.
  for ev,el in ET.iterparse(fp,events=('end',)):
   if not el.tag.endswith('}row'):continue
   count+=1;d=cells(el)
   if count==1:header=d
   elif count==2:desc=d
   else:
    if d.get('G') is not None and str(d.get('G')).lower()!='all':el.clear();continue
    if d.get('H') is not None and str(d.get('H')).lower()!='all':el.clear();continue
    outrows.append(d)
   el.clear()
 print('rows after all all',len(outrows))
 hd={col:val for col,val in header.items() if any(s in (str(val).lower()+' '+str(desc.get(col,'')).lower()) for s in ['account','save','old age','pension','insurance','emergency','borrow','financial worry','resilien','income'])}
 hd.update({col:val for col,val in header.items() if val in targets})
 print('matched columns',len(hd));
 for col,val in sorted(hd.items(),key=lambda kv:col_idx(kv[0])):
  print(col,val,desc.get(col,''))
 dest=out/'findex_all_adults.csv'
 keys=sorted(hd,key=col_idx)
 with open(dest,'w',newline='') as f:
  writer=csv.writer(f);writer.writerow([hd[k] for k in keys]);writer.writerows([[r.get(k) for k in keys] for r in outrows])
