from pathlib import Path
import tarfile,hashlib
files=sorted(f for f in Path('runtime_v10').rglob('*') if f.is_file())
scripts=sorted(Path('deploy_37563').glob('start_v10_*.sh'))
assert len(scripts)==2
manifest=Path('w81_work/w81.sha256')
with tarfile.open('w81_work/final.tgz','w:gz') as tar, manifest.open('w',newline='\n') as out:
 for f in files+scripts:
  assert not f.is_symlink()
  dest=f.name if f in scripts else f.as_posix()
  out.write(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+dest+'\n')
  tar.add(f,dest)
 out.flush()
 tar.add(manifest,manifest.name)
print(len(files),hashlib.sha256(manifest.read_bytes()).hexdigest())
