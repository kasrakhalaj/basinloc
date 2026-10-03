import pytest

from experiments.research_archive import create, restore, verify


def test_archive_restores_exact_bytes_and_refuses_conflicts(tmp_path):
    root=tmp_path/'repo';(root/'run').mkdir(parents=True)
    (root/'run/source.py').write_bytes(b'first\r\nsecond\n')
    archive=tmp_path/'bundle.zip'
    manifest=create(archive,root,['run'])
    assert verify(archive)==manifest
    dest=tmp_path/'restored';restore(archive,dest)
    assert (dest/'run/source.py').read_bytes()==b'first\r\nsecond\n'
    restore(archive,dest)  # Identical existing evidence is safe.
    (dest/'run/source.py').write_text('do not replace')
    with pytest.raises(ValueError,match='overwrite'):
        restore(archive,dest)
    assert (dest/'run/source.py').read_text()=='do not replace'
    with pytest.raises(ValueError,match='must be new'):
        create(archive,root,['run'])


def test_archive_rejects_changed_bytes_and_unsafe_targets(tmp_path):
    root=tmp_path/'repo';root.mkdir();(root/'file').write_text('evidence')
    archive=tmp_path/'bundle.zip';create(archive,root,['file'])
    archive.write_bytes(archive.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='checksum'):
        verify(archive)
    with pytest.raises(ValueError,match='unsafe'):
        create(tmp_path/'unsafe.zip',root,['..'])
