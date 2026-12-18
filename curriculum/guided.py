"""Optional V6 demonstration batching with frozen ordinary-play targets."""
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from curriculum.diagnostics.acquisition_metrics import node_depths
from curriculum.legacy.run_curriculum_v4 import tensors


def compact(states):
    # Pack only the already certified inputs, not the pickled simulator objects.
    return tuple(t.numpy() for t in tensors(states,'cpu'))


def pack_demo(row, *, spatial=False):
    depths = node_depths(row['paths'])
    if len(depths)!=len(row['nodes']) or row['depth']<2:
        raise ValueError('Invalid demonstration tree')
    groups = {'root':[], 'intermediate':[], 'finish':[]}
    for node,depth in zip(row['nodes'],depths):
        label = np.zeros(len(node['states']),dtype=bool)
        label[node['valid']] = True
        if not label.any():
            raise ValueError('Missing certified actions')
        kind = 'root' if depth==0 else 'finish' if depth==row['depth']-1 else 'intermediate'
        sample = (compact(node['states']),label)
        if spatial and len(row['paths'])==1 and kind!='finish':
            # Localize the demonstrated future T pivot in visible coordinates.
            (x,y), *_ = row['paths'][0][-1]
            y += 1-row['env'].player.hidden_rows
            x += 1
            if 0<=x<10 and 0<=y<20:
                sample += (10*y+x,)
        groups[kind].append(sample)
    if not groups['root'] or not groups['finish']:
        raise ValueError('Missing demonstration endpoints')
    return groups


def forward(model, samples, device):
    inputs = [torch.as_tensor(np.concatenate(parts),device=device)
              for parts in zip(*(x[0] for x in samples))]
    return model(*inputs).reshape(-1).split([len(x[1]) for x in samples])


def guided_loss(model, demos, anchors, device, margin, weight):
    # Candidate scores are independent across positions. Reduce per position
    # so a board with many moves does not receive additional weight.
    scores = forward(model,demos+anchors,device)
    labels = torch.as_tensor(np.concatenate([d[1] for d in demos]),device=device)
    masks = labels.split([len(d[1]) for d in demos])
    losses = []
    for q,mask in zip(scores,masks):
        good = q.masked_fill(~mask,-torch.inf).max()
        other = q.masked_fill(mask,-torch.inf).max()
        losses.append(F.relu(margin+other-good))
    ranking = torch.stack(losses).mean()
    targets = torch.as_tensor(np.concatenate([a[1] for a in anchors]),device=device)
    chunks = targets.split([len(a[1]) for a in anchors])
    preserve = torch.stack([F.smooth_l1_loss(q-q.mean(),t-t.mean())
                            for q,t in zip(scores[len(demos):],chunks)]).mean()
    return ranking + weight*preserve, ranking.detach(), preserve.detach()


class Guided:
    """A deterministic cache rebuilt from the same inputs on full resume."""
    head = None

    def __init__(self, a, dataset, refs, model):
        from curriculum.run_curriculum_v6 import Bank, choose, read_json
        if a.retention or a.batch!=8 or a.root_probability!=.5:
            raise ValueError('Guided mode requires batch 8, root probability .5 and no separate retention draws')
        if read_json(a.bank/'complete.json')['signature']!=dataset.signature():
            raise ValueError('Advanced bank is incomplete or changed')
        controls = Bank(a.guided_controls,2)
        if read_json(a.guided_controls/'collection_config.json')['semantics']!=[model.observation_version,model.recovery_weight]:
            raise ValueError('Incompatible control observations')
        # The source policy has not yet been updated or replaced by resume weights.
        self.anchors = []
        model.eval()
        held = {key for m in dataset.meta if m['split']!='train' for key in m['keys']}
        with torch.no_grad():
            for ref in choose(controls.controls['train'],a.anchor_count,a.seed+71):
                r = controls.get(ref)
                if r['key'] in held:
                    raise ValueError('Evaluation leak in ordinary-play examples')
                parts = compact(r['states'])
                values = model(*(torch.as_tensor(x,device=a.device) for x in parts))
                target = values.detach().flatten().cpu().numpy()
                if not np.isfinite(target).all():
                    raise ValueError('Invalid anchor scores')
                self.anchors.append((parts,target))
        print('FROZEN_TARGETS',len(self.anchors),flush=True)
        self.groups = {k:[] for k in ('raised','original','donation','triple')}
        if any(m.get('category')=='opening' for m in dataset.meta):
            self.groups['opening'] = []
        self.spatial_weight = getattr(a,'spatial_weight',0.)
        if self.spatial_weight:
            if model.architecture!='combined_pruned_v1':
                raise ValueError('Spatial pilot expects a pruned combined CNN')
            # Training-only head. Policy state dicts and inference are unchanged.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(a.seed+99)
                self.head = torch.nn.Sequential(
                    torch.nn.Conv2d(model.delta.width,32,3,padding=1),torch.nn.SiLU(),
                    torch.nn.Conv2d(32,1,1)).to(a.device)
        for i,ref in enumerate(sorted(refs),1):
            r = dataset.get(ref)
            key = r['augmentation']['category']
            self.groups[key].append(pack_demo(r,spatial=self.head is not None))
            if i%500==0:
                print('PACKED',i,flush=True)
        if not all(self.groups.values()):
            raise ValueError('Missing demonstration family')
        self.settings = dict(version=1,controls=controls.signature(),anchors=a.anchor_count,
                             anchor_weight=a.anchor_weight,counts={k:len(v) for k,v in self.groups.items()})
        if self.head is not None:
            self.settings.update(spatial_weight=self.spatial_weight,head_lr=a.head_lr)
        self.draws = Counter()
        self.losses = []

    def update(self,model,rng,a):
        families = ['raised']*4 + ['original','donation','triple','triple']
        # One Triple finish per update. Shuffle the other finish and four
        # starting positions across families, retaining intermediate practice.
        families.remove('triple')
        roles = ['root']*4 + ['intermediate']*2 + ['finish']
        if 'opening' in self.groups:
            # A cold start and a second opening decision in every update.
            families = ['raised','raised',rng.choice(['raised','original']),
                        'donation','triple','opening']
            rng.shuffle(families)
            families.insert(0,'opening')
        else:
            rng.shuffle(families)
        demos = []
        for family,role in zip(families+['triple'],roles+['finish']):
            group = rng.choice(self.groups[family])
            if not group[role]:
                role = 'root'
            demos.append(rng.choice(group[role]))
            self.draws[family+'_'+role]+=1
        anchors = rng.sample(self.anchors,4)
        features = []
        if self.head is not None:
            hook = model.delta.blocks[2].register_forward_hook(lambda _,args,out: features.append(out))
        try:
            loss,ranking,preserve = guided_loss(model,demos,anchors,a.device,a.margin,a.anchor_weight)
        finally:
            if self.head is not None:
                hook.remove()
        metrics = [ranking,preserve]
        if self.head is not None:
            selected,targets = [],[]
            offset = 0
            for sample in demos:
                if len(sample)==3:
                    selected.append(offset+int(np.flatnonzero(sample[1])[0]))
                    targets.append(sample[2])
                offset+=len(sample[1])
            if not targets:
                raise ValueError('Missing spatial labels for this update')
            logits = self.head(features[0][selected]).flatten(1)
            labels = torch.tensor(targets,device=a.device)
            spatial = F.cross_entropy(logits,labels)
            loss = loss+self.spatial_weight*spatial
            metrics.extend([spatial.detach(),(logits.detach().argmax(1)==labels).float().mean()])
        loss.backward()
        self.losses.append(torch.stack(metrics))
        return loss.item()

    def metrics(self):
        stats = dict(draws=dict(self.draws))
        if self.losses:
            names = ('ranking','centered_q_loss','pivot_loss','pivot_accuracy')
            stats.update(zip(names,torch.stack(self.losses).mean(0).tolist()))
        self.losses.clear()
        self.draws.clear()
        return stats
