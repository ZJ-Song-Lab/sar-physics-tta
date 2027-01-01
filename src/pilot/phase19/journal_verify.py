"""Check all figure dimensions, fonts and text against the final CAS manuscript."""
from pathlib import Path
import re,json,hashlib
from collections import Counter
import pymupdf as fitz
from PIL import Image
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'papers'/'figures_journal'
cats=json.loads((OUT/'catalog.json').read_text(encoding='utf-8'))
def spans(p):
    return [(s,ln['dir']) for b in p.get_text('dict',flags=0)['blocks'] for ln in b['lines'] for s in ln['spans'] if s['text'].strip()]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def verify():
    report={'assets':[], 'figures':len(cats)}
    errors=[]
    # A scene ID must never appear in reader-facing text. Keep scores and seed values.
    scene_id = re.compile(r'(?<![\d.])0\d{5}(?!\d)')
    def check_ids(label, value):
        if '\x00' in value or '\ufffd' in value: errors.append((label,'missing glyph'))
        if scene_id.search(value): errors.append((label,'scene identifier'))
    check_ids('catalog',json.dumps(cats,ensure_ascii=False))
    for file in (OUT/'figure_index.json',OUT.parent/'elsevier_isprs/main.tex'):
        check_ids(file.name,file.read_text(encoding='utf8'))
    with fitz.open(OUT/'SAR_figure_atlas_ZH.pdf') as atlas:
        for page in atlas: check_ids('atlas '+str(page.number+1),page.get_text())
    for row in cats:
        name=row['stem']
        number=row['figure']
        for lang,base in [('en',OUT),('zh',OUT/'zh')]:
            path=base/(name+'.pdf')
            doc=fitz.open(path);p=doc[0]
            assert len(doc)==1 and abs(p.rect.width-491.04)<.04
            check_ids(lang+' '+name,p.get_text())
            info=spans(p)
            allfonts=sorted({s['font'] for s,d in info})
            sizes=sorted({round(s['size'],1) for s,d in info})
            if not set(sizes)<={9.,10.}:errors.append((lang,name,sizes))
            if lang=='en' and not all('TimesNewRoman' in f for f in allfonts):errors.append((name,allfonts))
            for s,d in info:
                if d!=(1.,0.): errors.append((name,'rotation',s['text']))
                r=fitz.Rect(s['bbox'])
                if not (p.rect+(-.6,-.6,.6,.6)).contains(r):errors.append((lang,name,'edge',s['text']))
                if round(s['size'],1)==10. and s['color']!=0:errors.append((lang,name,'title colour',s['text']))
            if lang=='en':height=p.rect.height
            else:assert abs(height-p.rect.height)<.04
            png=path.with_suffix('.png')
            with Image.open(png) as img:
                assert img.width==2728 and abs(img.info['dpi'][0]-400)<.1
                assert abs(img.height-400*p.rect.height/72)<1.2
            report['assets'].append(dict(n=number,lang=lang,name=name,font_pt=sizes,fonts=allfonts,
                height=round(height,2),sha256=digest(path),png_sha256=digest(png)))
    article=fitz.open(OUT.parent/'elsevier_isprs/main.pdf')
    report['pages']=len(article)
    fignums=[];locations={}
    for p in article:
        t=p.get_text()
        check_ids('manuscript '+str(p.number+1),t)
        pagefigs=re.findall(r'Figure\s+(\d+)\s*[:.]',t)
        fignums+=list(map(int,pagefigs))
        for n in pagefigs:locations[n]=p.number+1
        if '??' in t:errors.append((p.number+1,'unresolved'))
        if not re.search(r'Page\s*'+str(p.number+1)+r'\s*of\s*'+str(len(article))+r'\b',t):errors.append((p.number+1,'footer'))
        for s,d in spans(p):
            if s['bbox'][0]<50 or s['bbox'][2]>545.5:errors.append((p.number+1,'margin',s['text'][:30]))
    report['figure_pages']=locations
    if fignums!=list(range(1,23)):errors.append(('figures',fignums))
    report['display_sizes_pt']=sorted({round(s['size'],2) for p in article for s,d in spans(p) if 'TimesNewRoman' in s['font']})
    report['paper_sha256']=digest(OUT.parent/'elsevier_isprs/main.pdf')
    report['issues']=errors
    report['passed']=not errors
    (OUT/'verification.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    print(len(report['assets']), 'bilingual pairs of PDF + PNG files;',len(article),'pages;',len(fignums),'captions;',report['display_sizes_pt'],'pt')
    print('issues',len(errors),ascii(errors[:12]))
    assert not errors
if __name__=='__main__':verify()
