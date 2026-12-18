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


def pack_trajectories(row):
    """Map the certified replay tree's preorder nodes to complete lock paths."""
    paths = row['paths']
    if not paths or any(len(p)!=row['depth'] for p in paths):
        raise ValueError('Expected complete equal-length certified paths')
    iterator = iter(row['nodes'])
    prefixes = {}

    def visit(prefix, tails):
        groups = {}
        for tail in tails:
            if tail:
                groups.setdefault(tail[0],[]).append(tail[1:])
        if not groups:
            return
        node = next(iterator)
        mask = np.zeros(len(node['states']),dtype=bool)
        mask[node['valid']] = True
        if not mask.any():
            raise ValueError('Missing certified actions')
        prefixes[prefix] = (compact(node['states']),mask)
        for action,remaining in groups.items():
            if any(remaining):
                visit(prefix+(action,),remaining)

    visit((),paths)
    if next(iterator,None) is not None:
        raise ValueError('Unexpected extra replay nodes')
    return [tuple(prefixes[tuple(path[:i])] for i in range(len(path))) for path in paths]


def forward(model, samples, device):
    inputs = [torch.as_tensor(np.concatenate(parts),device=device)
              for parts in zip(*(x[0] for x in samples))]
    return model(*inputs).reshape(-1).split([len(x[1]) for x in samples])


def hardest_demo(model, candidates, device, margin):
    """Choose a bounded hard example by current ranking-margin violation.

    Unknown actions are comparison alternatives, not proven tactical failures.
    Inference is read-only: no gradients, dropout, or running-stat updates.
    Ties retain the seeded proposal order.
    """
    training = model.training
    try:
        model.eval()
        with torch.no_grad():
            scores = forward(model,candidates,device)
            violations = []
            for q,(_,labels,*_) in zip(scores,candidates):
                mask = torch.as_tensor(labels,device=device,dtype=torch.bool)
                if not mask.any():
                    raise ValueError('Missing certified action')
                if not torch.isfinite(q).all():
                    raise FloatingPointError('Nonfinite mining scores')
                good = q[mask].max()
                other = q[~mask].max() if (~mask).any() else good-margin
                violations.append((margin+other-good).clamp_min(0))
            values = torch.stack(violations).cpu().tolist()
        index = max(range(len(values)),key=values.__getitem__)
        return candidates[index],values[index]
    finally:
        model.train(training)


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
        self.trajectory_mode = getattr(a,'trajectory_mode',False)
        self.groups = {} if self.trajectory_mode else {k:[] for k in ('raised','original','donation','triple')}
        if not self.trajectory_mode and any(m.get('category')=='opening' for m in dataset.meta):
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
            key = r.get('augmentation',{}).get('category',r.get('external_family','other'))
            if self.trajectory_mode:
                self.groups.setdefault(key,[]).append(pack_trajectories(r))
            else:
                self.groups[key].append(pack_demo(r,spatial=self.head is not None))
            if i%500==0:
                print('PACKED',i,flush=True)
        if not self.groups or not all(self.groups.values()):
            raise ValueError('Missing demonstration family')
        self.settings = dict(version=1,controls=controls.signature(),anchors=a.anchor_count,
                             anchor_weight=a.anchor_weight,counts={k:len(v) for k,v in self.groups.items()})
        if self.head is not None:
            self.settings.update(spatial_weight=self.spatial_weight,head_lr=a.head_lr)
        if getattr(a,'hard_demo_pool',1)>1:
            self.settings.update(hard_demo_pool=a.hard_demo_pool,hard_demo_slots=a.hard_demo_slots)
        if self.trajectory_mode:
            self.settings.update(trajectory_mode=True)
        self.draws = Counter()
        self.losses = []

    def trajectory_update(self,model,rng,a):
        # Every update traverses one whole certified path. The model scores all
        # legal moves at each prefix, but the next state is the teacher state
        # (teacher forcing), not an unverified continuation of a wrong move.
        family = rng.choice(sorted(self.groups))
        proposals = [rng.choice(rng.choice(self.groups[family]))
                     for _ in range(a.hard_demo_pool)]
        if len(proposals)>1:
            root,gap = hardest_demo(model,[p[0] for p in proposals],a.device,a.margin)
            path = next(p for p in proposals if p[0] is root)
        else:
            path = proposals[0]
        # Evaluate all decisions in order, retaining per-depth feedback.
        # Per-prefix backward bounds memory even for much longer paths.
        all_known = True
        ranking_sum = 0.
        model.train()
        for depth,sample in enumerate(path):
            q = forward(model,[sample],a.device)[0]
            mask = torch.as_tensor(sample[1],device=a.device,dtype=torch.bool)
            known = bool(mask[q.detach().argmax()].item())
            all_known &= known
            good = q[mask].max()
            other = q[~mask].max() if (~mask).any() else good-a.margin
            ranking = F.relu(a.margin+other-good)
            (ranking/len(path)).backward()
            ranking_sum += ranking.detach().item()/len(path)
            self.draws[f'{family}_depth_{depth}_attempts']+=1
            self.draws[f'{family}_depth_{depth}_known']+=int(known)
            self.draws['teacher_forced_corrections']+=int(not known)
        anchors = rng.sample(self.anchors,4)
        scores = forward(model,anchors,a.device)
        preserve = torch.stack([F.smooth_l1_loss(q-q.mean(),
                            (target:=torch.as_tensor(sample[1],device=a.device))-target.mean())
                            for q,sample in zip(scores,anchors)]).mean()
        (a.anchor_weight*preserve).backward()
        self.draws['trajectories']+=1
        self.draws['trajectory_positions']+=len(path)
        self.draws[family+'_trajectories']+=1
        self.draws[family+'_all_known']+=int(all_known)
        self.losses.append(torch.stack([preserve.new_tensor(ranking_sum),preserve.detach()]))
        return ranking_sum+a.anchor_weight*preserve.detach().item()

    def update(self,model,rng,a):
        if getattr(self,'trajectory_mode',False):
            return self.trajectory_update(model,rng,a)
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
        mining_pool = getattr(a,'hard_demo_pool',1)
        mining_slots = getattr(a,'hard_demo_slots',2)
        mined = 0

        def draw(family,role):
            group = rng.choice(self.groups[family])
            actual_role = role if group[role] else 'root'
            return rng.choice(group[actual_role]),actual_role

        for family,role in zip(families+['triple'],roles+['finish']):
            if mining_pool>1 and mined<mining_slots and role=='root':
                proposed = [draw(family,role) for _ in range(mining_pool)]
                sample,gap = hardest_demo(model,[p[0] for p in proposed],a.device,a.margin)
                actual_role = next(r for s,r in proposed if s is sample)
                self.draws['hard_root_slots']+=1
                self.draws['hard_root_margin_violations']+=int(gap>0)
                mined+=1
            else:
                sample,actual_role = draw(family,role)
            demos.append(sample)
            self.draws[family+'_'+actual_role]+=1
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
