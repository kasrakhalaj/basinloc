"""Portable byte-preserving research archives; restoration never overwrites differences."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def manifest_path(archive):
    return Path(archive).with_suffix('.manifest.json')


def verify(archive):
    archive=Path(archive)
    manifest=json.loads(manifest_path(archive).read_text())
    if sha256(archive.read_bytes()).hexdigest()!=manifest['archive_sha256']:
        raise ValueError('archive checksum mismatch')
    with ZipFile(archive) as z:
        if len(z.namelist())!=len(manifest['files']) or set(z.namelist())!=set(manifest['files']):
            raise ValueError('archive member set mismatch')
        for name,digest in manifest['files'].items():
            if sha256(z.read(name)).hexdigest()!=digest:
                raise ValueError('member checksum mismatch: '+name)
    return manifest


def create(archive, root, includes):
    archive=Path(archive);root=Path(root).resolve()
    if archive.exists() or manifest_path(archive).exists():
        raise ValueError('archive and manifest must be new')
    files=set()
    for relative in includes:
        target=(root/relative).resolve()
        if target==root or not target.is_relative_to(root) or not target.exists():
            raise ValueError('missing or unsafe archive target: '+str(relative))
        files.update(p for p in (target.rglob('*') if target.is_dir() else [target])
                     if p.is_file() and '__pycache__' not in p.parts)
    hashes={};archive.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(archive,'x',ZIP_DEFLATED,compresslevel=6) as z:
        for path in sorted(files):
            name=path.relative_to(root).as_posix();data=path.read_bytes()
            hashes[name]=sha256(data).hexdigest();z.writestr(name,data)
    manifest_path(archive).write_text(json.dumps(dict(
        archive_sha256=sha256(archive.read_bytes()).hexdigest(),files=hashes),indent=2))
    return verify(archive)


def restore(archive, destination):
    manifest=verify(archive);destination=Path(destination).resolve()
    # Validate every path and existing file before writing anything.
    for name,digest in manifest['files'].items():
        path=(destination/name).resolve()
        if not path.is_relative_to(destination) or path==destination:
            raise ValueError('unsafe archive path: '+name)
        if path.exists() and (not path.is_file() or sha256(path.read_bytes()).hexdigest()!=digest):
            raise ValueError('restore would overwrite a different file: '+name)
    with ZipFile(archive) as z:
        for name,digest in manifest['files'].items():
            path=destination/name
            if not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(z.read(name))
            if sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError('restored checksum mismatch: '+name)
    return manifest


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('create','verify','restore'))
    ap.add_argument('archive',type=Path)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--include',nargs='+')
    ap.add_argument('--destination',type=Path)
    args=ap.parse_args()
    if args.action=='create':
        if not args.include:ap.error('create requires --include')
        result=create(args.archive,args.root,args.include)
    elif args.action=='restore':
        if args.destination is None:ap.error('restore requires --destination')
        result=restore(args.archive,args.destination)
    else:
        result=verify(args.archive)
    print(f"{args.action}: verified {len(result['files'])} files; SHA256 {result['archive_sha256']}")
