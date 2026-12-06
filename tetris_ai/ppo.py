"""Opponent-blind PPO over ragged sets of legal placements."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .model import MultiplayerCNN
from .bag_search import blind_states


class PPOModel(nn.Module):
    algorithm='ppo'
    architecture='ppo_classic'
    observation_version=4
    recovery_weight=1.

    def __init__(self):
        super().__init__()
        self.backbone=MultiplayerCNN(4,'classic')
        del self.backbone.optimizer
        self.value_head=nn.Sequential(nn.Linear(256+52,128),nn.ReLU(),nn.Linear(128,1))
        for head in (self.backbone.fc_V,self.backbone.fc_A):
            nn.init.orthogonal_(head[-1].weight,gain=.01);nn.init.zeros_(head[-1].bias)
        nn.init.zeros_(self.value_head[-1].bias)

    def features(self,states,device):
        states=blind_states(states)
        board=torch.as_tensor(np.asarray([s[0] for s in states]),dtype=torch.float32,device=device).unsqueeze(1)
        scalars=torch.as_tensor(np.asarray([s[1] for s in states]),dtype=torch.float32,device=device)
        action=torch.as_tensor(np.asarray([s[2] for s in states]),dtype=torch.float32,device=device)
        b=self.backbone
        x=F.relu(b.norm1(b.conv1(board)))
        x=F.relu(b.norm2(b.conv2(x)))
        x=F.relu(b.norm3(b.conv3(x))).flatten(1)
        x=F.relu(b.fc_conv(x))
        common=torch.cat((x,scalars/b.scalar_scale),dim=1)
        logits=b.fc_V(common)+b.fc_A(torch.cat((common,action/b.action_scale),dim=1))
        return logits.flatten(),common

    def policy_value(self,states,device):
        if not states:raise ValueError('PPO requires at least one legal candidate')
        logits,common=self.features(states,device)
        # An order-invariant function of the complete legal candidate set is a
        # state value; it does not depend on which action is sampled.
        value=self.value_head(common.mean(dim=0,keepdim=True)).squeeze()
        return torch.distributions.Categorical(logits=logits),value

    @torch.no_grad()
    def batch_predict(self,states,device='cpu'):
        if not states:return []
        return self.features(states,device)[0].cpu().tolist()


def advantages(rewards,values,dones,bootstrap,gamma=.99,lam=.95):
    result=np.zeros(len(rewards),dtype=np.float32)
    last=0.
    for i in reversed(range(len(rewards))):
        next_value=bootstrap if i==len(rewards)-1 else values[i+1]
        alive=1.-float(dones[i])
        delta=rewards[i]+gamma*alive*next_value-values[i]
        last=delta+gamma*lam*alive*last
        result[i]=last
    return result,result+np.asarray(values,dtype=np.float32)


def clipped_surrogate(log_ratio,advantage,clip=.2):
    ratio=log_ratio.exp()
    return -torch.minimum(ratio*advantage,ratio.clamp(1-clip,1+clip)*advantage)


def update(model,optimizer,rollout,bootstrap,device,epochs=4,batch_size=8,clip=.2,
           target_kl=.02,entropy_coef=.01,value_coef=.5,kl_check=None):
    # Optional diagnostic override, invoked only when the ordinary gate fires.
    # Normal training keeps the historical sampled-action minibatch gate.
    adv,returns=advantages([r['reward'] for r in rollout],[r['value'] for r in rollout],
                           [r['done'] for r in rollout],bootstrap)
    adv=(adv-adv.mean())/(adv.std()+1e-8)
    stats=[];stopped=False;max_kl=0.;norms=[];optimizer_updates=0
    model.train()
    for epoch in range(epochs):
        order=np.random.permutation(len(rollout))
        for start in range(0,len(order),batch_size):
            indices=order[start:start+batch_size]
            optimizer.zero_grad(set_to_none=True)
            batch=[]
            # Accumulate one candidate-set graph at a time to bound GPU memory.
            for index in indices:
                row=rollout[index]
                dist,value=model.policy_value(row['states'],device)
                logp=dist.log_prob(torch.tensor(row['action'],device=device))
                delta=logp-row['logp']
                policy=clipped_surrogate(delta,float(adv[index]),clip)
                value_loss=.5*(value-float(returns[index])).square()
                entropy=dist.entropy()
                loss=policy+value_coef*value_loss-entropy_coef*entropy
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite PPO loss')
                (loss/len(indices)).backward()
                with torch.no_grad():
                    kl=(delta.exp()-1-delta).item()
                    batch.append(dict(policy_loss=policy.item(),value_loss=value_loss.item(),
                        entropy=entropy.item(),approx_kl=kl,clip_fraction=float(abs(delta.exp().item()-1)>clip)))
            batch_kl=float(np.mean([s['approx_kl'] for s in batch]))
            max_kl=max(max_kl,batch_kl)
            stop_kl=batch_kl
            if batch_kl>1.5*target_kl and kl_check is not None:
                stop_kl=float(kl_check(model,rollout,device,batch_kl))
                if not np.isfinite(stop_kl):raise FloatingPointError('Nonfinite diagnostic KL')
            if stop_kl>1.5*target_kl:
                optimizer.zero_grad(set_to_none=True);stopped=True;break
            norm=nn.utils.clip_grad_norm_(model.parameters(),.5)
            if not torch.isfinite(norm):raise FloatingPointError('Nonfinite PPO gradients')
            optimizer.step()
            optimizer_updates+=1;norms.append(float(norm))
            stats.extend(batch)
        if stopped:break
    metrics={key:float(np.mean([s[key] for s in stats])) for key in stats[0]} if stats else {}
    metrics.update(early_stop=int(stopped),epochs_attempted=epoch+1,samples_updated=len(stats),
                   optimizer_updates=optimizer_updates,max_batch_kl=max_kl,
                   mean_gradient_norm=float(np.mean(norms)) if norms else 0.)
    return metrics
