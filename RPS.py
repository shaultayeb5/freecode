# AI-generated research implementation; not personal certification work.
from collections import Counter
from random import Random
BEAT={'R':'P','P':'S','S':'R'}
moves='RPS'
class Player:
 def __init__(self):
  self.o=[]; self.m=[]; self.pred={}; self.score=Counter()
 def move(self,last):
  if last:
   self.o.append(last)
   for k,p in self.pred.items():self.score[k]=.97*self.score[k]+(p==last)
  p={}
  for name,h in [('opp',self.o),('self',self.m)]:
   if h:
    p[name+'freq']=Counter(h[-30:]).most_common(1)[0][0]
    for n in range(1,7):
     if len(h)>=n:
      target=tuple(h[-n:])
      samples=[self.o[i] for i in range(n,len(self.o)) if tuple(h[i-n:i])==target]
      if name=='self':samples=[self.o[i] for i in range(n-1,len(self.o)) if tuple(h[i-n+1:i+1])==target]
      if samples:p[(name,n)]=Counter(samples[-40:]).most_common(1)[0][0]
   if len(h)>0:
    for shift in range(3):
     p[(name,'shift',shift)]=moves[(moves.index(h[-1])+shift)%3]
  for lag in range(1,min(10,len(self.o))+1):p[('lag',lag)]=self.o[-lag]
  self.pred=p
  out=BEAT[p[max(p,key=lambda k:self.score[k])]] if p else 'R'
  self.m.append(out)
  return out
def player(prev_play):
 global model
 if not prev_play:model=Player()
 return model.move(prev_play)
