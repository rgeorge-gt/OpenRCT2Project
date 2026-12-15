import numpy as np
from agents.q_learning import TabularQAgent

def test_masked_action_selection():
    a=TabularQAgent(4,9,seed=10)
    obs=np.zeros(9)
    for _ in range(30):
        chosen=a.act(obs, np.array([True,False,False,False]))
        assert chosen==0

def test_q_update():
    a=TabularQAgent(2,9)
    obs=np.zeros(9)
    a.update(obs,1,3.0,obs,True)
    assert a._values(a.key(obs))[1]>0


def test_checkpoint_roundtrip_and_loan_bins(tmp_path):
    from agents.run_artifacts import save_q, load_q
    a=TabularQAgent(3,13,seed=123)
    x=np.zeros(13); x[6]=100
    y=x.copy(); y[6]=50
    assert a.key(x)!=a.key(y)
    a.update(x,1,5.,y,True)
    a.config.epsilon=.17
    path=tmp_path/'q_policy.npz'
    save_q(path,a,[{'episode':0}])
    b=TabularQAgent(3,13,seed=7)
    assert load_q(path,b)==[{'episode':0}]
    assert np.array_equal(a.q[a.key(x)],b.q[b.key(x)])
    assert b.config.epsilon==.17
    assert a.rng.random()==b.rng.random()
