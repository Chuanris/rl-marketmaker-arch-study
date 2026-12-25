"""A policy that never quotes should earn 0. In the original simulator it does not: 20 hidden lots are sold at the close."""
import sys, time, numpy as np
from unittest.mock import MagicMock
sys.modules['torch']=MagicMock(); import os; HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..')); sys.path[:0] = [ROOT, os.path.dirname(HERE)]
from simulation.market_gym import Market
env=sys.argv[1]; N=int(sys.argv[2])
m=Market({'market_env':env,'execution_agent':'rl_agent','volume':20,'seed':100,'terminal_time':150,'time_delta':15,'drop_feature':'drift','maker_rebate':0.,'taker_fee':0.})
idle=np.zeros(7,np.float32); idle[-1]=1
R=[];D=[];Dr=[];V=[];steps=0;t0=time.time()
for i in range(N):
    m.reset(); done=False
    ag=m.agents['rl_agent']; v0=ag.volume; inv0=m.agent_inventory
    while not done:
        o,r,done,_,info=m.step((idle,idle)); steps+=1
    R.append(info['reward']);Dr.append(info['drift']);D.append(m.agents['strategic_agent'].direction if env=='strategic' else '-')
R=np.array(R);D=np.array(D)
print(f"{env:9s} idle policy: mean={R.mean():+.2f} std={R.std():.2f} | start volume={v0} reported inventory={inv0} | sold at close={ag.market_sells} | corr(return,price drift)={np.corrcoef(R,Dr)[0,1]:.2f} | {steps/(time.time()-t0):.0f} steps/s")
for d in ('buy','sell'):
    if (D==d).any(): print('    whale',d,f'mean={R[D==d].mean():+.2f}',f'n={(D==d).sum()}')
