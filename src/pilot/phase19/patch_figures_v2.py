from pathlib import Path
p=Path('code/pilot/phase19/make_figures_elsevier_v2.py'); s=p.read_text(encoding='utf-8'); s=s.replace("allv.mode.isin", "allv['mode'].isin").replace("allv.mode=='", "allv['mode']=='"); p.write_text(s,encoding='utf-8')
