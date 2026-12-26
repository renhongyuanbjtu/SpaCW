import torch
from torch import nn

def mlp(n,h,out):
    return nn.Sequential(nn.Linear(n,h),nn.SiLU(),nn.Linear(h,out))

class Arm(nn.Module):
    def __init__(self, backbone, arm, genes):
        super().__init__()
        self.base = backbone
        self.arm = arm
        if arm == 'A':
            return
        self.gene = nn.Embedding(genes,8)
        self.project = nn.Linear(1,backbone.gene.weight.shape[1],bias=False)
        nn.init.zeros_(self.project.weight)
        # Same lightweight prediction head in B/C/D, starts as identity.
        self.aux_scale = nn.Parameter(torch.ones(genes))
        if arm in ('C','D'):
            self.gate = mlp(8+8,24,1)
        if arm == 'D':
            self.key = mlp(16+2+1,24,8)
            nn.init.zeros_(self.key[-1].weight)
            nn.init.zeros_(self.key[-1].bias)

    def read(self, inputs, active):
        if self.arm == 'A':
            return None,None
        e, state, offset, distance, mask = inputs
        emb = self.gene(active)
        logits = (-0.5*distance.square()).unsqueeze(-1)
        if self.arm == 'D':
            key = self.key(torch.cat((state,offset,distance.unsqueeze(-1)),dim=-1))
            logits = logits + key @ emb.T / (8**0.5)
        weights = logits.masked_fill(~mask[:,:,None], -1e9).softmax(dim=1)*mask[:,:,None]
        m = (weights*e).sum(1)
        if self.arm in ('C','D'):
            variance = (weights*(e-m[:,None]).square()).sum(1)
            eff = 1/weights.square().sum(1).clamp_min(1e-6)
            avg = (weights*distance[:,:,None]).sum(1)
            nearest = distance.masked_fill(~mask,20).min(1).values[:,None].expand_as(m)
            directional = []
            for axis in range(2):
                side = (offset[:,:,axis]>=0)[:,:,None]
                plus,minus = weights*side,weights*(~side)
                a,b = plus.sum(1),minus.sum(1)
                contrast = (plus*e).sum(1)/a.clamp_min(1e-6)-(minus*e).sum(1)/b.clamp_min(1e-6)
                directional.extend((contrast*(a*b>0),a.expand_as(m)))
            features = torch.stack((nearest,avg.expand_as(m),eff.clamp_max(16).expand_as(m)/16,
                                    variance,*directional),dim=-1)
            gate = self.gate(torch.cat((features,emb.expand(len(m),-1,-1)),dim=-1)).squeeze(-1).sigmoid()
            m = gate*m
        hint = m*self.aux_scale[active]
        return self.project(hint.unsqueeze(-1)),hint

    def forward(self,x,t,c,active,features):
        position,env,extra = features
        b = self.base
        if extra is None:
            return b(x,t,c,active,(position,env))
        angle = torch.pi*t
        ctx = b.cluster.weight[c]+b.time(torch.stack((angle.sin(),angle.cos()),-1))
        ctx = ctx+b.pos(position)+b.env(env)
        tokens = b.value(x.unsqueeze(-1))+b.gene(active)+ctx[:,None]+extra
        tokens = torch.cat((ctx[:,None],tokens),dim=1)
        for block in b.blocks:
            tokens = block(tokens)
        return b.readout(tokens[:,1:]).squeeze(-1)

