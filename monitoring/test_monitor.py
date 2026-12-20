import pandas as pd
import pytest
from train import prefixes
from monitor import compare, quality


def test_prefix():
    actions = pd.DataFrame({"run_id":["a"]*6+["b"],"step_idx":[0,1,2,3,4,5,0],
                            "token":["view"]*5+["leak","short"]})
    assert prefixes(actions).to_dict()=={"a":"view ; view ; view ; view ; view"}
    with pytest.raises(ValueError):
        prefixes(pd.concat([actions,actions]))


def test_bad_data():
    with pytest.raises(ValueError):
        quality(pd.DataFrame({"failed":[0,1],"score":[.3,1.2]}))
    with pytest.raises(ValueError):
        quality(pd.DataFrame({"failed":[1,1],"score":[.3,.8]}))


def test_alerts(tmp_path):
    ref = pd.DataFrame({"score":[.1,.2,.7,.8]*100,"errors":[0,1,1,2]*100,
                        "framework":["A","B"]*200,"failed":[0,0,1,1]*100})
    clean = compare(ref,ref,tmp_path)
    assert not clean["performance_alert"] and not clean["drift_alert"]
    altered = ref.assign(score=1-ref.score/10,errors=ref.errors+3)
    bad = compare(ref,altered,tmp_path)
    assert bad["performance_alert"] and bad["drift_alert"]
    assert bad["drift"]["count"]==2
