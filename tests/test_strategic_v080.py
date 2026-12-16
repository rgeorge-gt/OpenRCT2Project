import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from agents.offline_replay import load_transitions,warmstart,sha
from agents.q_learning import TabularQAgent,QConfig
from agents.strategic import strategic_policy,curriculum_plan,guided_action
from agents.run_artifacts import save_q,load_q
from gameplay.catalog import ActionSpec
from gameplay.construction import Survey,MapCell,plan_construction
from rewards.integrated import V2_WEIGHTS


def test_replay_boundaries_and_rescale(tmp_path):
    cat=tmp_path/'cat';cat.write_text('catalog');baseline=tmp_path/'base';baseline.write_text('baseline')
    cfg={'catalog_sha256':sha(cat),'baseline_sha256':sha(baseline),'mode':'scenario_native','reward_scheme':'integrated_magnitude_v2','ticks':1024,'actions':[{'name':'wait'},{'name':'borrow'}]}
    def js(name,obj):(tmp_path/name).write_text(json.dumps(obj))
    js('configuration.json',cfg);js('baseline_reference.json',{'signature':[0,0,0,0,100000,0]});js('q_training.json',[{'attempt':'a'},{'attempt':'b'}]);js('ppo_checkpoint_progress.json',{'attempt':'p','committed_timesteps':0})
    def r(attempt,step,act,loan,done=False):
        return dict(phase='q',attempt=attempt,step=step,action_index=act,action=cfg['actions'][act]['name'],observation=[0.]*22,reward=0.,loan_raw=loan,ticks=step*1024,terminated=done,truncated=False,executed=True,error=None,reward_components={k:0. for k in V2_WEIGHTS})
    rows=[r('a',1,0,100000),r('a',2,1,110000),r('a',3,0,110000,True),r('b',1,0,100000)]
    (tmp_path/'training_steps.jsonl').write_text('\n'.join(map(json.dumps,rows)))
    data,audit=load_transitions(tmp_path,cat,baseline)
    assert len(data)==2 and audit['boundary_or_invalid']==1
    assert data[0][2]==pytest.approx(-5.125)
    assert data[0][5].tolist()==[True,False] and data[1][4]
    a=TabularQAgent(2,22,QConfig(supported_only=True));assert warmstart(a,data,passes=4)==8
    path=tmp_path/'q.npz';save_q(path,a,[]);b=TabularQAgent(2,22);load_q(path,b)
    assert b.config.supported_only and sum(v.sum() for v in b.visits.values())==8
    baseline.write_text('changed')
    with pytest.raises(ValueError):load_transitions(tmp_path,cat,baseline)


def mock_map(blocked=()):
    paths={(x,5):[dict(type='footpath',baseZ=80,isQueue=False,slopeDirection=None)] for x in range(1,20)}
    cells={(x,y):MapCell(x,y,(dict(type='surface',baseZ=80,slope=0,waterHeight=0,hasOwnership=True), *([dict(type='track')] if (x,y) in blocked else paths.get((x,y),[])))) for x in range(1,20) for y in range(1,17)}
    return Survey((21,18),(1,1,19,16),cells,paths,frozenset(paths))


def test_incremental_geometry_exact_after_local_edit():
    cache={};a=mock_map();ref=plan_construction(a,cash_raw=10000,max_per_kind=3)
    assert plan_construction(a,cash_raw=10000,max_per_kind=3,flat_cache=cache)==ref
    assert cache
    b=mock_map({(8,7),(9,7),(10,7)})
    assert plan_construction(b,cash_raw=10000,max_per_kind=3,flat_cache=cache)==plan_construction(b,cash_raw=10000,max_per_kind=3)
    c=mock_map();assert plan_construction(c,cash_raw=10000,max_per_kind=3,flat_cache=cache)==ref


def fake_env(cash=7225,debt=100000):
    specs=[ActionSpec('wait','wait'),ActionSpec('hire_mechanic','staff_hire',{'staff_type':'mechanic'}),ActionSpec('hire_handyman','staff_hire',{'staff_type':'handyman'}),ActionSpec('borrow','loan_borrow'),ActionSpec('build','flat_ride_build')]
    return SimpleNamespace(last_snapshot={'cash':cash,'bank_loan':debt,'guests':132,'rating':817,'suggested_guest_maximum':200,'finance':{'staff':[],'maintenance_rides':{}},'rides':[],'guest_happiness':{'mean_happiness':190}},_resolved_specs=specs,specs=specs,steps=0,_recent_profit_rate=0.)


def test_strategy_staff_and_debt_caps_and_legal_mask():
    env=fake_env();mask=np.ones(5,dtype=bool)
    assert strategic_policy(env,mask)==1
    mask[1]=False;assert strategic_policy(env,mask)==2
    env.last_snapshot['cash']=-50;env.last_snapshot['bank_loan']=150000
    assert strategic_policy(env,mask)==0
    env.last_snapshot['bank_loan']=100000;assert strategic_policy(env,mask)==3
    a=TabularQAgent(5,22,QConfig(supported_only=True));mask=np.array([True,False,False,False,False])
    for i in range(50):assert guided_action(a,np.zeros(22),mask,env,i/50,'stabilize')[0]==0
    assert [ticks for _,ticks in curriculum_plan()]==[32768,131072,262144]


def test_dqn_masked_targets_and_prediction():
    pytest.importorskip('torch');from agents.masked_dqn import MaskedDQN
    model=MaskedDQN(3);o=np.zeros(22,dtype=np.float32);m=np.array([False,True,False])
    data=[(o,1,-1.,o,False,m,1024),(o,1,-1000.,o,True,np.zeros(3,dtype=bool),1024)]
    assert np.isfinite(model.train(data,steps=4)).all()
    assert model.act(o,m)==1


def test_ppo_warmstart_on_mock_environment(tmp_path):
    gym=pytest.importorskip('gymnasium');pytest.importorskip('sb3_contrib')
    from agents.ppo import create_ppo
    from agents.ppo_warmstart import warmstart_ppo
    class Mock(gym.Env):
        observation_space=gym.spaces.Box(-1,1,shape=(22,),dtype=np.float32)
        action_space=gym.spaces.Discrete(3)
        def reset(self,*,seed=None,options=None):return np.zeros(22,dtype=np.float32),{}
        def step(self,a):return np.zeros(22,dtype=np.float32),0.,False,False,{}
        def get_action_mask(self):return np.array([True,True,False])
    model=create_ppo(Mock(),n_steps=8,batch_size=4,device='cpu')
    path=tmp_path/'trace';path.write_text('\n'.join(json.dumps(dict(phase='q',action_source='heuristic',executed=True,error=None,before_mask=[True,True,False],before_observation=[0.]*22,action_index=1)) for _ in range(8)))
    assert warmstart_ppo(model,path,epochs=1)['used']==8
    model.learn(total_timesteps=8)
    assert model.predict(np.zeros(22,dtype=np.float32),action_masks=np.array([False,True,False]),deterministic=True)[0]==1
