"""Temel GRU modeli."""
from torch import nn
from common import HIDDEN, DROPOUT, train_model
class GRU(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.rnn=nn.GRU(n,HIDDEN,batch_first=True)
        self.head=nn.Sequential(nn.Dropout(DROPOUT),nn.Linear(HIDDEN,1))
    def forward(self,x):
        outputs,_=self.rnn(x)
        return self.head(outputs[:,-1]).squeeze(-1)
if __name__=='__main__': train_model('GRU',GRU)
