"""CNN + GRU + öğrenilebilir zamansal attention."""
import torch
from torch import nn
from common import HIDDEN, DROPOUT, train_model
class HybridAttention(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(n,HIDDEN,3,padding=1),nn.ReLU())
        self.gru=nn.GRU(HIDDEN,HIDDEN,batch_first=True)
        self.score=nn.Sequential(nn.Linear(HIDDEN,HIDDEN),nn.Tanh(),nn.Linear(HIDDEN,1,bias=False))
        self.head=nn.Sequential(nn.Dropout(DROPOUT),nn.Linear(HIDDEN,1))
    def forward(self,x):
        z=self.conv(x.transpose(1,2)).transpose(1,2)
        h,_=self.gru(z)
        a=torch.softmax(self.score(h).squeeze(-1),dim=1)
        self.attention_weights=a.detach()
        context=torch.sum(h*a.unsqueeze(-1),dim=1)
        return self.head(context).squeeze(-1)
if __name__=='__main__': train_model('Hybrid',HybridAttention)
