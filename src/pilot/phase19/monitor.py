"""Monitor the visible cards only during this experiment."""
from pathlib import Path
import sys,time,subprocess
here=Path(__file__).resolve().parent
if __name__=='__main__':
    target=Path(sys.argv[1]).stem
    assert target in ('augment','train','evaluate','probe','counterfactual','ablate','extract','benchmark','sensor','repeat','lattice','coupling','restart')
    with (here/f'gpu_{target}.csv').open('w') as f:
        f.write('time,index,utilization,memory_MiB,power_W,temp_C\n')
        r=subprocess.Popen([sys.executable,'-u','-B',str(here/(target+'.py')),*sys.argv[2:]])
        while r.poll() is None:
            try:
                v=subprocess.check_output(['nvidia-smi','--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw,temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=4)
                f.write(v);f.flush()
            except (OSError,subprocess.SubprocessError):pass
            try:r.wait(timeout=2)
            except subprocess.TimeoutExpired:pass
    sys.exit(r.returncode)






