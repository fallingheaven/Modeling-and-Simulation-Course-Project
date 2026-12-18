"""Fast deterministic tests. No training or API activity."""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import unittest
from unittest import mock
import uuid
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from improvement_data import (data_for, code, dest, horizon, old, selected)
from train_improvements import imitation
from jev_mountaincar import Budget, LABELS, MODEL, parse, request_data
from prompt_pair import SEEDS


class ImprovementTests(unittest.TestCase):
    def test_margin_values_and_gradients(self):
        q=torch.tensor([[1.,2.,0.],[0.,-0.5,1.],[2.,3.,4.]],requires_grad=True)
        a=torch.tensor([[0],[2],[1]])
        m=imitation(q,a,'margin')
        self.assertAlmostEqual(m.item(),(1.8+0+1.8)/3,places=5)
        m.backward()
        torch.testing.assert_close(q.grad,torch.tensor([[-1.,1.,0.],[0.,0.,0.],[0.,-1.,1.]])/3)
        for x in [q+17,-q]:
            expected=sum(max(float(v)+(0 if j==int(act) else .8) for j,v in enumerate(row))
                         -float(row[act]) for row,act in zip(x.detach(),a.flatten()))/len(q)
            self.assertAlmostEqual(imitation(x,a,'margin').item(),expected,places=5)
        self.assertAlmostEqual(imitation(q,a,'bc').item(),float(-q.log_softmax(1).gather(1,a).detach().mean()),places=5)


    def test_supervision_follows_label(self):
        q=torch.zeros(3,3,requires_grad=True)
        for what in ('bc','margin'):
            q.grad=None
            imitation(q,torch.arange(3),what).backward()
            assert (q.grad.diagonal()<0).all()
            assert (q.grad.sum(1).abs()<1e-7).all()
        with self.assertRaises(RuntimeError):
            imitation(q,torch.arange(3),'other')


    def test_only_one_control_changes(self):
        a=code('A')
        for arm,changed in [('D','objective'),('BC','objective'),('T','interval'),('S','fmt'),('F','source'),
                            ('B','source'),('C14','source'),('P','source'),('Z','source')]:
            assert {k for k,v in code(arm).items() if v!=a[k]}=={changed}
        assert {k for k,v in code('RD').items() if v!=code('R')[k]}=={'objective'}
        assert all(horizon(a)==270 for a in ['R','RD','RBC'])
        for seed in SEEDS:
            assert old('A',seed) and old('B',seed) and old('C14',seed)
            assert old('R',seed)==(seed==42069)
            assert dest('D',seed)!=dest('A',seed)
            assert dest('R',seed)!=dest('RD',seed)


    def test_training_split_and_filter(self):
        filtered,info=selected()
        assert set(filtered['episodes'])=={row['selected'] for row in info}
        assert max(filtered['episodes'])<=20
        assert all(r['selected']==r['i']+10*(r['x2']>r['x1']) for r in info)
        assert data_for('F').episode_lengths==[200]*10
        assert data_for('R').episode_lengths==[100]*30
        for k,v in vars(data_for('A')).items():
            np.testing.assert_array_equal(v,getattr(data_for('D'),k))


    def test_jev_offline_contract(self):
        import jev_mountaincar as j
        tmp=Path(__file__).parent / ('dry_'+uuid.uuid4().hex)
        for ctx in (mock.patch.object(j,'CACHE',tmp),
                    mock.patch.object(j,'build_opener',side_effect=AssertionError('unexpected network')),
                    mock.patch.dict(os.environ,{},clear=False)):
            ctx.start()
            self.addCleanup(ctx.stop)
        os.environ.pop('TYPESAFE_API_KEY',None)
        state=(-.431,-.015)
        request=request_data(state)
        assert 'left' in request['state'] and '0.015' in request['state']
        assert tuple(request['questions']['move']['criteria'])==LABELS
        with self.assertRaises(RuntimeError):
            Budget(True,1,.01)
        with self.assertRaises(RuntimeError):
            Budget(False,0,0).ask('panel/dry',state)
        os.environ['TYPESAFE_API_KEY']='unit-test-only'
        with self.assertRaises(StopIteration):
            Budget(True,1,1e-9).ask('panel/limit',state)
        sample=dict(model=MODEL,answers=dict(move=dict(type='choice',choice='left',
                       probabilities=dict(left=.72,coast=.08,right=.20))),usage=dict(input_tokens=302))
        assert parse(sample)['action']==0
        for bad in ({'choice':'right'},{'probabilities':{'left':1.}},
                    {'probabilities':{'left':1.,'coast':0.,'right':float('nan')}}):
            q=copy.deepcopy(sample)
            q['answers']['move'].update(bad)
            with self.assertRaises(RuntimeError):
                parse(q)


if __name__=='__main__':
    unittest.main()
