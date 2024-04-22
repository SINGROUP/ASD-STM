import torch
import torch.nn as nn


class AttentionGate2d(nn.Module):
    def __init__(self, q_ch, x_ch, attn_ch):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(q_ch, attn_ch, kernel_size=1, padding=0),
            nn.BatchNorm2d(attn_ch)
            )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(x_ch, attn_ch, kernel_size=1, padding=0),
            nn.BatchNorm2d(attn_ch)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(attn_ch, 1, kernel_size=1, padding=0),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU()
        
    def forward(self,q,x):
        q1 = self.W_g(q)
        x1 = self.W_x(x)
        psi = self.relu(q1+x1)
        psi = self.psi(psi)

        return x*psi


class Conv2dBlock(nn.Module):
    def __init__(self,ch_in,ch_out, output_activation=True):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3,stride=1,padding=1,bias=True),
            nn.LeakyReLU(0.1),
            nn.Conv2d(ch_out, ch_out, kernel_size=3,stride=1,padding=1,bias=True),
        )
        self.output_activation = output_activation
        self.act = nn.LeakyReLU(0.1)
        self.bnorm = nn.BatchNorm2d(ch_out)

    def forward(self,x):
        x = self.conv(x)
        if self.output_activation:
            x = self.bnorm(x)
            x = self.act(x)
        return x


class Conv2dUp(nn.Module):
    def __init__(self, ch_in, ch_out, act=nn.LeakyReLU(0.1)):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(ch_in, ch_out, kernel_size=4, stride=2, padding=1),
			act,
            nn.Conv2d(ch_out, ch_out, kernel_size=3, padding=1),
            act,
		    nn.BatchNorm2d(ch_out),
        )

    def forward(self,x):
        x = self.up(x)
        return x


class Conv2dDown(nn.Module):
    def __init__(self, ch_in, ch_out, act=nn.LeakyReLU(0.1)):
        super().__init__()
        self.up = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=4, stride=2, padding=1),
			act,
            nn.Conv2d(ch_out, ch_out, kernel_size=3, padding=1),
            act,
		    nn.BatchNorm2d(ch_out),
        )

    def forward(self,x):
        x = self.up(x)
        return x
