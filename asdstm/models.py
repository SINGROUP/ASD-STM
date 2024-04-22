import torch
import torch.nn as nn

from .layers import AttentionGate2d, Conv2dBlock, Conv2dUp, Conv2dDown


class AttentionUNet2d(nn.Module):
    def __init__(self,img_ch=1,output_ch=1, act=nn.LeakyReLU(0.1)):
        super().__init__()

        self.act = act
        encode_dims = [64, 128, 256, 512, 1024]
        decode_dims = list(reversed(encode_dims))
        attn_dims = [dim//2 for dim in decode_dims]
        up_relu = [True, True, True, True]

        self.encode = nn.ModuleList([
            Conv2dBlock(ch_in=encode_dims[i], ch_out=encode_dims[i+1]) for i in range(len(encode_dims)-1)
        ])

        self.upscale = nn.ModuleList([
            Conv2dUp(ch_in=decode_dims[i], ch_out=decode_dims[i+1]) for i in range(len(encode_dims)-1)
        ])

        self.attention = nn.ModuleList([
            AttentionGate2d(decode_dims[i+1], decode_dims[i+1], attn_dims[i+1]) for i in range(len(encode_dims)-1)
        ])

        self.decode = nn.ModuleList([
            Conv2dBlock(decode_dims[i], decode_dims[i+1], output_activation=up_relu[i]) for i in range(len(encode_dims)-1)
        ])

        self.downscale = nn.ModuleList([
            Conv2dDown(ch_in=encode_dims[i], ch_out=encode_dims[i]) for i in range(len(encode_dims)-1)
        ])

        self.conv_in = Conv2dBlock(ch_in=1, ch_out=encode_dims[0])
        self.conv_out = nn.Conv2d(decode_dims[-1], 1, kernel_size=1, stride=1, padding=0)


    def forward(self,x):
        inputs = []
        x_i = self.conv_in(x)
        
        for down, encoder in zip(self.downscale, self.encode):
            inputs.append(x_i)
            x_i = down(x_i)
            x_i = encoder(x_i)

        for up, attention, decoder in zip(self.upscale, self.attention, self.decode):
            x_i = up(x_i) # x_i is the query for next AG
            x_l = inputs.pop() # x_l is the input feature vector from skip connection
            attn_i = attention(x_i, x_l)
            x_i = torch.cat([attn_i, x_i], dim=1)
            x_i = decoder(x_i)
        
        x_i = self.act(self.conv_out(x_i))
        return x_i
