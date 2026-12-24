"""Verified, resumable Runpod S3 downloads. No running GPU or Runpod API key needed."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import uuid

from tetris_ai.portable_paths import relative_path
from .common import atomic_json, inside, sha256


def read_object(client,bucket,key,limit=32*1024*1024):
    body=client.get_object(Bucket=bucket,Key=key)['Body']
    try:
        raw=body.read(limit+1)
        if len(raw)>limit:raise ValueError('Oversized manifest')
        return raw
    finally:
        body.close()


def windows_safe(name):
    name=relative_path(name)
    reserved={'CON','PRN','AUX','NUL',*[f'COM{i}' for i in range(1,10)],*[f'LPT{i}' for i in range(1,10)]}
    for part in name.split('/'):
        if any(c in part for c in ':<>"|?*') or part.rstrip(' .')!=part or part.split('.')[0].upper() in reserved:
            raise ValueError('Unsafe Windows artifact path')
    return name


def download(client,bucket,prefix,destination):
    prefix=relative_path(prefix).rstrip('/')+'/'
    pointer=json.loads(read_object(client,bucket,prefix+'latest.json'))
    manifest_key=relative_path(pointer['manifest'])
    if not manifest_key.startswith('snapshots/'):raise ValueError('Invalid snapshot pointer')
    raw=read_object(client,bucket,prefix+manifest_key)
    if hashlib.sha256(raw).hexdigest()!=pointer['sha256']:raise ValueError('Manifest hash mismatch')
    manifest=json.loads(raw)
    destination=Path(destination).resolve()
    # Each publication has its own directory; newer population.json never replaces an older result.
    target=inside(destination,Path(manifest_key).stem)
    target.mkdir(parents=True,exist_ok=True)
    seen=set()
    for item in manifest['files']:
        name=windows_safe(item['path'])
        if name.casefold() in seen:raise ValueError('Case-colliding artifact names')
        seen.add(name.casefold())
        digest=item['sha256']
        if not re.fullmatch('[0-9a-f]{64}',digest) or item['object']!='objects/'+digest:
            raise ValueError('Invalid content-addressed object')
        path=inside(target,name)
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            if path.stat().st_size==item['size'] and sha256(path)==digest:continue
            raise FileExistsError('Existing local artifact differs: '+name)
        temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
        try:
            client.download_file(bucket,prefix+item['object'],str(temp))
            if temp.stat().st_size!=item['size'] or sha256(temp)!=digest:
                raise ValueError('Downloaded artifact failed SHA-256: '+name)
            temp.replace(path)
        finally:temp.unlink(missing_ok=True)
    atomic_json(target/'download-receipt.json',dict(manifest_sha256=pointer['sha256'],
        completed=manifest['completed'],final=manifest['final'],files=len(manifest['files'])))
    return target


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True,help='Non-secret endpoint, region, bucket, prefix, destination, optional profile')
    a=p.parse_args()
    c=json.loads(a.config.read_text())
    if not re.fullmatch(r'https://s3api-[a-z0-9-]+\.runpod\.io/?',c['endpoint']):
        p.error('Use the official datacenter-specific Runpod S3 HTTPS endpoint')
    import boto3
    from botocore.config import Config
    session=boto3.Session(profile_name=c.get('profile'))
    client=session.client('s3',endpoint_url=c['endpoint'],region_name=c['region'],
        config=Config(signature_version='s3v4',s3={'addressing_style':'path'},
                      retries={'max_attempts':5,'mode':'standard'},connect_timeout=15,read_timeout=120))
    print(download(client,c['bucket'],c['prefix'],c['destination']))


if __name__=='__main__':main()
