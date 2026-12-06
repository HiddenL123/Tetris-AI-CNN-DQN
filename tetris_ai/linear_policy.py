"""Experimental five-feature placement policy; independent of CNN training."""
import numpy as np
import torch
from torch import nn

PRESETS={'balanced':(1.,1.,.15,.08,.2),'aggressive':(2.5,.7,.1,.05,.2),
         'defensive':(.5,1.5,.2,.12,.2)}
# Fix holes coefficient at1: positive rescaling cannot change greedy decisions.
LOW=np.log([.05,.01,.005,.01])
HIGH=np.log([8.,2.,1.,2.])


def weights_from_theta(theta):
    theta=np.asarray(theta,dtype=float)
    if theta.shape!=(4,) or not np.isfinite(theta).all():raise ValueError('Four finite log ratios required')
    attack,bump,height,lines=np.exp(np.clip(theta,LOW,HIGH))
    return [float(attack),1.,float(bump),float(height),float(lines)]


def theta_from_weights(weights):
    w=np.asarray(weights,dtype=float)
    if w.shape!=(5,) or not np.isfinite(w).all() or (w<=0).any():raise ValueError('Five positive weights required')
    return np.log(w[[0,2,3,4]]/w[1])


def update_distribution(mean,std,thetas,scores,elite_count=3):
    if not 1<=elite_count<=len(thetas) or len(thetas)!=len(scores):raise ValueError('Invalid CEM population')
    indices=sorted(range(len(scores)),key=lambda i:tuple(scores[i]),reverse=True)[:elite_count]
    elite=np.asarray(thetas)[indices]
    return (np.clip(.5*np.asarray(mean)+.5*elite.mean(axis=0),LOW,HIGH),
            np.maximum(.15,.5*np.asarray(std)+.5*elite.std(axis=0)),indices)


class LinearPolicy(nn.Module):
    observation_version=4
    recovery_weight=1.
    prediction_kind='policy'

    def __init__(self,weights):
        super().__init__()
        values=np.asarray(weights,dtype=float)
        if values.shape!=(5,) or not np.isfinite(values).all():raise ValueError('Five finite weights required')
        self.weights=tuple(float(v) for v in values)
        # Device adapter for the shared opponent API; no trainable network.
        self.anchor=nn.Parameter(torch.empty(0),requires_grad=False)
        self.eval()

    def batch_predict(self,states,device=None):
        if not states:return np.empty(0,dtype=np.float32)
        s=np.asarray([state[1] for state in states])
        attack,holes,bump,height,lines=self.weights
        return attack*s[:,7]-holes*s[:,9]-bump*s[:,10]-height*s[:,11]+lines*s[:,8]
