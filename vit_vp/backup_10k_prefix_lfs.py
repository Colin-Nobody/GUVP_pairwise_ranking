#!/usr/bin/env python3
"""Back up the 10k prefix cache in independently verified Git LFS shards.

Original cached files are never removed by this program. Every shard is pushed,
downloaded into a separate empty LFS store, checked, and committed before the
next shard. A final local cleanup requires a separate complete-backup audit.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'output/vit_vp_10k_v8/prefix'
STATE = ROOT / 'output/vit_vp_10k_v8/cache_backup_lfs'
BRANCH = 'backup-10k-prefix-cache-20261107'
BASE = 'refs/heads/backup-135city-survey-20261107'
PREFIX = 'cache_backups/vit_vp_10k_v8_prefix'
SHARD_SIZE = 250

def run(args, **kwargs):
    return subprocess.run(args, cwd=ROOT, check=True, **kwargs)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def lfs(storage, *args, **kwargs):
    return run(['git', '-c', f'lfs.storage={storage}', 'lfs', *args], **kwargs)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-new-shards', type=int, default=0)
    args = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((CACHE/'metadata.json').read_text())
    with (CACHE/'edge512/index.csv').open(newline='') as f: rows = list(csv.DictReader(f))
    if len(rows)!=10000 or len({r['image_id'] for r in rows})!=10000 or metadata['image_count']!=10000:
        raise ValueError('Cache index does not describe 10,000 unique images')
    rows.sort(key=lambda r:r['image_id'])
    for r in rows:
        path=CACHE/'edge512'/r['file']
        if not path.is_file() or Path(r['file']).name!=r['file'] or r['file']!=r['image_id']+'.npz':
            raise ValueError(f'Invalid or missing cache file: {path}')
    total=sum((CACHE/'edge512'/r['file']).stat().st_size for r in rows)
    if total!=metadata['edges']['512']['bytes']:
        raise ValueError('Cache byte count differs from training metadata')
    state_path=STATE/'state.json'
    identity={'index_sha256':sha(CACHE/'edge512/index.csv'),'metadata_sha256':sha(CACHE/'metadata.json'),
              'files':len(rows),'bytes':total,'shard_size':SHARD_SIZE,'branch':BRANCH}
    if state_path.exists():
        state=json.loads(state_path.read_text())
        if state['identity']!=identity: raise ValueError('Cache changed since backup began')
    else:
        parent=run(['git','rev-parse',BASE],capture_output=True,text=True).stdout.strip()
        state={'identity':identity,'base_commit':parent,'head':parent,'shards':[]}
        state_path.write_text(json.dumps(state,indent=2)+'\n')
    index_temp=STATE/'index.git'
    count=0
    for number,start in enumerate(range(0,len(rows),SHARD_SIZE)):
        if number<len(state['shards']): continue
        if args.max_new_shards and count>=args.max_new_shards: break
        if shutil.disk_usage('/tmp').free < 2*1024**3:
            raise RuntimeError('Less than 2 GiB available for safe shard staging')
        batch=rows[start:start+SHARD_SIZE]; name=f'prefix_edge512_{number:03d}.tar'
        with tempfile.TemporaryDirectory(prefix='guvp-lfs-shard-',dir='/tmp') as temp:
            tmp=Path(temp); archive=tmp/name; records=[]
            with tarfile.open(archive,'w',format=tarfile.PAX_FORMAT,dereference=True) as tar:
                for row in batch:
                    path=CACHE/'edge512'/row['file']; record={'file':row['file'],'size':path.stat().st_size,'sha256':sha(path)}
                    info=tar.gettarinfo(str(path),arcname='edge512/'+row['file']); info.uid=info.gid=0; info.uname=info.gname=''; info.mtime=0
                    if not info.isfile() or info.size != record['size']:
                        raise ValueError(f'Cache archive entry is not actual file content: {path}')
                    with path.open('rb') as f: tar.addfile(info,f)
                    records.append(record)
                for arcname,path in [('metadata.json',CACHE/'metadata.json'),('edge512/index.csv',CACHE/'edge512/index.csv')]:
                    info=tar.gettarinfo(str(path),arcname=arcname); info.uid=info.gid=0; info.uname=info.gname=''; info.mtime=0
                    with path.open('rb') as f: tar.addfile(info,f)
                data=(json.dumps({'shard':number,'files':records},indent=2)+'\n').encode()
                info=tarfile.TarInfo('shard_manifest.json'); info.size=len(data); info.mtime=0; tar.addfile(info,io.BytesIO(data))
            with tarfile.open(archive,'r') as check:
                for record in records:
                    item=check.getmember('edge512/'+record['file'])
                    h=hashlib.sha256()
                    with check.extractfile(item) as f:
                        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
                    if not item.isfile() or item.size!=record['size'] or h.hexdigest()!=record['sha256']:
                        raise ValueError(f'Archive member failed validation: {record["file"]}')
            oid=sha(archive); size=archive.stat().st_size
            manifest_dir=STATE/'manifests'; manifest_dir.mkdir(exist_ok=True)
            manifest_file=manifest_dir/f'shard_{number:03d}.json'
            manifest_file.write_text(json.dumps({'shard':number,'files':records,'archive_sha256':oid},indent=2)+'\n')
            print(f'shard {number+1}/40: created {size} bytes; sha256={oid}',flush=True)
            storage=tmp/'upload'; verification=tmp/'verify'
            with archive.open('rb') as f:
                pointer=lfs(storage,'clean','--',name,stdin=f,capture_output=True).stdout
            expected=f'oid sha256:{oid}'.encode()
            if expected not in pointer or f'size {size}'.encode() not in pointer:
                raise ValueError('LFS pointer does not match archive')
            lfs(storage,'push','--object-id','origin',oid)
            print(f'shard {number+1}/40: uploaded; verifying remote download',flush=True)
            with (tmp/'downloaded.tar').open('wb') as f:
                lfs(verification,'smudge','--',name,input=pointer,stdout=f,stderr=subprocess.PIPE)
            if sha(tmp/'downloaded.tar')!=oid:
                raise ValueError('Remote shard failed SHA-256 verification')
            index_temp.unlink(missing_ok=True)
            env=dict(os.environ,GIT_INDEX_FILE=str(index_temp))
            run(['git','read-tree',state['head']],env=env)
            blob=run(['git','hash-object','-w','--stdin'],input=pointer,capture_output=True).stdout.decode().strip()
            path=f'{PREFIX}/{name}'
            run(['git','update-index','--add','--cacheinfo',f'100644,{blob},{path}'],env=env)
            gitattributes=(f'{PREFIX}/*.tar filter=lfs diff=lfs merge=lfs -text\n').encode()
            if number==0:
                current=run(['git','show',state['head']+':.gitattributes'],capture_output=True).stdout
                blobattr=run(['git','hash-object','-w','--stdin'],input=current+b'\n'+gitattributes,capture_output=True).stdout.decode().strip()
                run(['git','update-index','--cacheinfo',f'100644,{blobattr},.gitattributes'],env=env)
            tree=run(['git','write-tree'],env=env,capture_output=True,text=True).stdout.strip()
            commit=run(['git','commit-tree',tree,'-p',state['head']],input=f'Back up 10k cache shard {number+1}/40\n',capture_output=True,text=True).stdout.strip()
            run(['git','-c','core.hooksPath=/dev/null','push','origin',f'{commit}:refs/heads/{BRANCH}'])
            state['head']=commit; state['shards'].append({'number':number,'file':name,'sha256':oid,'bytes':size,'files':len(batch),'commit':commit})
            temp_state=state_path.with_suffix('.tmp'); temp_state.write_text(json.dumps(state,indent=2)+'\n'); temp_state.replace(state_path)
            print(f'shard {number+1}/40: verified and committed {commit[:12]}',flush=True)
        index_temp.unlink(missing_ok=True); count+=1
    if len(state['shards'])==40 and not state.get('complete_manifest_commit'):
        index_temp.unlink(missing_ok=True)
        env=dict(os.environ,GIT_INDEX_FILE=str(index_temp))
        run(['git','read-tree',state['head']],env=env)
        description=('10k V8 frozen-prefix cache backup\n\n'
            '40 independently verified Git LFS tar shards, 250 files each. '
            'Fetch actual Git LFS objects, then extract each tar into the same directory. '
            'Each tar contains edge512/*.npz, index.csv, metadata.json, and a per-file SHA-256 manifest. '
            'All shard hashes and the original cache identity are recorded in backup_manifest.json. '
            'The model and ordinary inference do not require these cached features.\n').encode()
        manifest=json.dumps(state,indent=2).encode()+b'\n'
        for path,data in [(f'{PREFIX}/README.txt',description),(f'{PREFIX}/backup_manifest.json',manifest)]:
            blob=run(['git','hash-object','-w','--stdin'],input=data,capture_output=True).stdout.decode().strip()
            run(['git','update-index','--add','--cacheinfo',f'100644,{blob},{path}'],env=env)
        tree=run(['git','write-tree'],env=env,capture_output=True,text=True).stdout.strip()
        commit=run(['git','commit-tree',tree,'-p',state['head']],input='Complete verified 10k prefix cache backup\n',capture_output=True,text=True).stdout.strip()
        run(['git','-c','core.hooksPath=/dev/null','push','origin',f'{commit}:refs/heads/{BRANCH}'])
        state['head']=commit; state['complete_manifest_commit']=commit
        temp_state=state_path.with_suffix('.tmp'); temp_state.write_text(json.dumps(state,indent=2)+'\n'); temp_state.replace(state_path)
        index_temp.unlink(missing_ok=True)
        print(f'Backup manifest committed: {commit}',flush=True)
    print(f'Backup progress: {len(state["shards"])}/40 shards; originals preserved.',flush=True)

if __name__=='__main__': main()
