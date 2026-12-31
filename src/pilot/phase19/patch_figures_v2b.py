from pathlib import Path
p=Path('code/pilot/phase19/make_figures_elsevier_v2.py'); s=p.read_text(encoding='utf-8'); s=s.replace('sm.split==sp','sm[\'split\']==sp').replace('sm.mode==mo','sm[\'mode\']==mo').replace('g.split==sp','g[\'split\']==sp').replace('g.split==sp','g[\'split\']==sp'); p.write_text(s,encoding='utf-8')
