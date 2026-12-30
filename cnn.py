"""Temel 1B CNN modeli."""
from torch import nn
from common import HIDDEN, DROPOUT, train_model
class CNN(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(n,HIDDEN,3,padding=1),nn.ReLU(),
            nn.Conv1d(HIDDEN,HIDDEN,3,padding=1),nn.ReLU(),nn.Flatten(),
            nn.Linear(HIDDEN*24,HIDDEN),nn.ReLU(),nn.Dropout(DROPOUT),nn.Linear(HIDDEN,1))
    def forward(self,x): return self.net(x.transpose(1,2)).squeeze(-1)
if __name__=='__main__': train_model('CNN',CNN)
