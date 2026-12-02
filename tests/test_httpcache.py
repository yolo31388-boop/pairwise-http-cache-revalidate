import pytest
import fullstack.httpcache as mod

CASES = [
    ("htc_etag_negotiate", (1,)),
    ("htc_concurrent_merge", (1,)),
    ("htc_304_local_copy", (1,)),
    ("htc_force_bypass", (1,)),
    ("htc_invalidate_broadcast", (1,)),
    ("htc_version_write", (1,)),
    ("load_httpcache", (1,)),
    ("build_httpcache", (1,)),
    ("render_httpcache", (1,)),
    ("validate_httpcache", (1,)),
    ("metrics_httpcache", (1,)),
    ("audit_httpcache", (1,)),
    ("fallback_httpcache", (1,)),
    ("determinism_httpcache", (1,)),
    ("replay_httpcache", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
