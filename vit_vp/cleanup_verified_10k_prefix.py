#!/usr/bin/env python3
"""Remove only locally cached prefix files after every remote shard is verified."""
import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'output/vit_vp_10k_v8/prefix'
STATE=ROOT/'output/vit_vp_10k_v8/cache_backup_lfs'
EXTERNAL=Path('/media/colin/白/GUVP_archive/vit_vp_10k_v8_prefix_edge512')

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def main():
    state=json.loads((STATE/'state.json').read_text())
    if len(state['shards'])!=40 or [s['number'] for s in state['shards']]!=list(range(40)):
        raise ValueError('Refusing cleanup: all 40 verified shards are required')
    if state.get('complete_manifest_commit') != state.get('head'):
        raise ValueError('Refusing cleanup: final backup manifest has not been published')
    remote=subprocess.run(['git','ls-remote','origin','refs/heads/'+state['identity']['branch']],cwd=ROOT,check=True,capture_output=True,text=True).stdout.strip().split()
    if not remote or remote[0]!=state['head']:
        raise ValueError('Refusing cleanup: remote branch does not match verified state')
    with (CACHE/'edge512/index.csv').open(newline='') as f: rows=list(csv.DictReader(f))
    if len(rows)!=10000 or sha(CACHE/'edge512/index.csv')!=state['identity']['index_sha256'] or sha(CACHE/'metadata.json')!=state['identity']['metadata_sha256']:
        raise ValueError('Refusing cleanup: cache index or metadata changed')
    expected={}
    for shard in state['shards']:
        info=json.loads((STATE/'manifests'/f'shard_{shard["number"]:03d}.json').read_text())
        if info['archive_sha256']!=shard['sha256'] or len(info['files'])!=250:
            raise ValueError('Shard manifest mismatch')
        for record in info['files']:
            if record['file'] in expected: raise ValueError('Duplicate cached image in manifests')
            expected[record['file']]=record
    if set(expected)!={r['file'] for r in rows}:
        raise ValueError('Manifests and cache index cover different files')
    external_root=EXTERNAL.resolve(strict=True); paths=[]
    for i,row in enumerate(rows,1):
        path=CACHE/'edge512'/row['file']; actual=path.resolve(strict=True); record=expected[row['file']]
        if path.is_symlink() and actual != external_root/row['file']:
            raise ValueError('Unexpected external symlink target')
        if not path.is_symlink() and actual!=path.absolute():
            raise ValueError('Unexpected local cache path')
        if actual.stat().st_size!=record['size'] or sha(actual)!=record['sha256']:
            raise ValueError(f'Cached file changed: {row["file"]}')
        paths.append((path,actual,path.is_symlink()))
        if i%1000==0: print(f'Cleanup preflight: {i}/10000 source hashes verified',flush=True)
    print('All source hashes and remote state verified; removing backed-up cached files',flush=True)
    for path,actual,is_link in paths:
        if is_link: actual.unlink(); path.unlink()
        else: path.unlink()
    (STATE/'cleanup_complete.json').write_text(json.dumps({'removed_files':len(paths),'verified_remote_commit':state['head'],'metadata_and_index_preserved':True},indent=2)+'\n')
    print('Cleanup complete: 10,000 cache files removed; index and metadata retained',flush=True)

if __name__=='__main__': main()
