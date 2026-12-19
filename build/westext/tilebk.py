# copy-on-write backups for the loop passes. Old layers -> build/westext/backup_old_tiles (originals, never overwritten);
# west_* layers -> build/westext/backup_west_s4 (s4_tile.py output). NEW_FILES.txt in each lists files a pass created.
import os,shutil
REPO='C:/Users/stica/repos/ctb-map/'; TL=REPO+'tiles/'
BK={'old':REPO+'build/westext/backup_old_tiles/','west':REPO+'build/westext/backup_west_s4/'}
def _k(p): return 'west' if p.startswith('west_') else 'old'
def _new(k):
    f=BK[k]+'NEW_FILES.txt'; return set(open(f).read().split()) if os.path.exists(f) else set()
def touch(p):
    """call before writing tile path p (relative to tiles/)"""
    k=_k(p); b=BK[k]+p; nf=_new(k)
    if os.path.exists(b) or p in nf: return
    if os.path.exists(TL+p): os.makedirs(os.path.dirname(b),exist_ok=True); shutil.copy2(TL+p,b)
    else:
        nf.add(p); os.makedirs(BK[k],exist_ok=True); open(BK[k]+'NEW_FILES.txt','w').write('\n'.join(sorted(nf))+'\n')
def restore():
    n=0
    for k,b in BK.items():
        if not os.path.isdir(b): continue
        for r,_,fs in os.walk(b):
            for f in fs:
                if f.endswith('.webp'):
                    src=os.path.join(r,f); dst=TL+os.path.relpath(src,b).replace('\\','/'); os.makedirs(os.path.dirname(dst),exist_ok=True); shutil.copy2(src,dst); n+=1
        for p in _new(k):
            if os.path.exists(TL+p): os.remove(TL+p); n+=1
        if os.path.exists(b+'NEW_FILES.txt'): os.remove(b+'NEW_FILES.txt')
    return n
