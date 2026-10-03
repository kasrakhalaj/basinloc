from hashlib import sha256

from src import multisource as api
from src import multisource_candidates, multisource_likelihood, multisource_model
from src import multisource_sdu, multisource_sparse
from src.research import snapshot_sources


def test_compatibility_imports_point_to_stage_implementations():
    for module,name in [(multisource_model,'MultiSourceConfig'),
                        (multisource_sparse,'sparse_recovery_bcs_fast_rvm'),
                        (multisource_candidates,'sparse_kmeans_initializer'),
                        (multisource_likelihood,'refine_ml_slsqp'),
                        (multisource_sdu,'estimate_multisource')]:
        assert getattr(api,name) is getattr(module,name)


def test_source_snapshots_include_nested_modules(tmp_path):
    root=tmp_path/'repo';module=root/'src/nested/algorithm.py'
    module.parent.mkdir(parents=True);module.write_bytes(b'def value():\r\n    return 42\r\n')
    report=snapshot_sources(root,tmp_path/'run')
    name='src/nested/algorithm.py'
    assert report['source_sha256'][name]==sha256(module.read_bytes()).hexdigest()
    assert (tmp_path/'run/source_snapshot'/name).read_bytes()==module.read_bytes()
