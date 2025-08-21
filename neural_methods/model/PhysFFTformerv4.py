import torch
import torch.nn as nn
import torch.nn.functional as F
import numbers
from einops import rearrange
import math
import numpy as np

def to_4d(x):
    return rearrange(x, 'b c t h w -> b t (h w) c')


# def to_4d(x, h, w):
#     return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
def to_5d(x, h, w):
    return rearrange(x, 'b t (h w) c -> b c t h w', h=h, w=w)
def as_tuple(x):
    return x if isinstance(x, tuple) else (x, x, x)

'''
Temporal Center-difference based Convolutional layer (3D version)
theta: control the percentage of original convolution and centeral-difference convolution
'''
class CDC_T(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, bias=False, theta=0.6):

        super(CDC_T, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)
        self.theta = theta

    def forward(self, x):
        out_normal = self.conv(x)

        if math.fabs(self.theta - 0.0) < 1e-8:
            return out_normal
        else:
            [C_out, C_in, t, kernel_size, kernel_size] = self.conv.weight.shape

            # only CD works on temporal kernel size>1
            if self.conv.weight.shape[2] > 1:
                kernel_diff = self.conv.weight[:, :, 0, :, :].sum(2).sum(2) + self.conv.weight[:, :, 2, :, :].sum(
                    2).sum(2)
                kernel_diff = kernel_diff[:, :, None, None, None]
                out_diff = F.conv3d(input=x, weight=kernel_diff, bias=self.conv.bias, stride=self.conv.stride,
                                    padding=0, dilation=self.conv.dilation, groups=self.conv.groups)
                return out_normal - self.theta * out_diff

            else:
                return out_normal
            
class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_5d(self.body(to_4d(x)), h, w)


class DFFN(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias,ft):

        super(DFFN, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.patch_size = 8

        self.dim = dim
        self.project_in = nn.Conv3d(dim, hidden_features * 2, kernel_size=1, padding=0, bias=bias)

        self.dwconv = nn.Conv3d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features * 2, bias=bias)

        self.temporal_fft = nn.Parameter(torch.ones((hidden_features * 2, ft//2+1, 1, 1)))
        self.project_out = nn.Conv3d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x_fft = torch.fft.rfft(x.float(),dim=2) # b,c,t//2+1,h,w
        x_fft = x_fft * self.temporal_fft
        x = torch.fft.irfft(x_fft, dim=2)

        x1, x2 = self.dwconv(x).chunk(2, dim=1)

        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


class FSAS(nn.Module):
    def __init__(self, dim, bias,ft,fh,fw):
        super(FSAS, self).__init__()

        self.to_hidden = CDC_T(dim, dim * 6, kernel_size=1, padding=0,bias=bias)
        self.to_hidden_dw = CDC_T(dim * 6, dim * 6, kernel_size=3, stride=1, padding=1, groups=dim * 6, bias=bias)

        self.project_out = nn.Conv3d(dim * 2, dim, kernel_size=1, bias=bias)

        self.norm = LayerNorm(dim * 2, LayerNorm_type='WithBias')
        self.patch_size = 4
        self.temporal_fft = nn.Parameter(torch.ones((dim * 2, ft//2+1,1,1)))
        self.spatial_fft = nn.Parameter(torch.ones((dim * 2,1,fh,fw//2+1)))
        self.fh = fh
        self.fw = fw

    def forward(self, x):
        # print(x.shape)
        hidden = self.to_hidden(x) # b,c,t,h,w -> b,6*c,t,h,w
        # print(hidden.shape)

        q, k, v = self.to_hidden_dw(hidden).chunk(3, dim=1) # b,2*c,t,h,w
        # print(q.shape)

        q_patch = rearrange(q, 'b c t (h patch1) (w patch2) -> b c t h w patch1 patch2', patch1=self.patch_size,
                            patch2=self.patch_size)
        k_patch = rearrange(k, 'b c t (h patch1) (w patch2) -> b c t h w patch1 patch2', patch1=self.patch_size,
                            patch2=self.patch_size)
        q_fft = torch.fft.rfft2(q_patch.float())
        k_fft = torch.fft.rfft2(k_patch.float())

        out = q_fft * k_fft

        out = torch.fft.irfft2(out, s=(self.patch_size, self.patch_size))
        out = rearrange(out, 'b c t h w patch1 patch2 -> b c t (h patch1) (w patch2)', patch1=self.patch_size,
                        patch2=self.patch_size)
        # print(out.shape)
        out = torch.fft.rfft2(out)
        # print(out.shape)
        out = out * self.spatial_fft
        out = torch.fft.irfft2(out,s=(self.fh,self.fw))
        
        out = torch.fft.rfft(out,dim=2) # b,c,t//2+1,h,w
        out = out * self.temporal_fft
        out = torch.fft.irfft(out,dim=2) # b,c,t,h,w
        out = self.norm(out)

        output = v * out

        output = self.project_out(output)

        return output


class Cross_FSAS(nn.Module):
    def __init__(self, dim, bias,ft,fh,fw):
        super(Cross_FSAS, self).__init__()

        self.to_hidden_v = CDC_T(dim, dim*2, kernel_size=1, padding=0,bias=bias)
        self.to_hidden_dw_v = CDC_T(dim*2, dim * 2, kernel_size=3, stride=1, padding=1, groups=dim * 2, bias=bias)

        self.to_hidden_qk = CDC_T(dim,dim*4, kernel_size=1, padding=0,bias=bias)
        self.to_hidden_dw_qk = CDC_T(dim*4,dim*4, kernel_size=3, stride=1, padding=1, groups=dim * 2, bias=bias)

        self.project_out = nn.Conv3d(dim * 2, dim, kernel_size=1, bias=bias)

        self.norm = LayerNorm(dim * 2, LayerNorm_type='WithBias')
        self.patch_size = 4
        self.temporal_fft = nn.Parameter(torch.ones((dim * 2, ft//2+1,1,1)))
        self.spatial_fft = nn.Parameter(torch.ones((dim * 2,1,fh,fw//2+1)))
        self.fh = fh
        self.fw = fw

    def forward(self, x, x_1):
        # print(x.shape)
        hidden_v = self.to_hidden_v(x) # b,c,t,h,w -> b,6*c,t,h,w
        hidden_qk = self.to_hidden_qk(x_1)
        # print(hidden.shape)
        q,k = self.to_hidden_dw_qk(hidden_qk).chunk(2,dim=1)
        v = self.to_hidden_dw_v(hidden_v) # b,2*c,t,h,w
        # print(q.shape)

        q_patch = rearrange(q, 'b c t (h patch1) (w patch2) -> b c t h w patch1 patch2', patch1=self.patch_size,
                            patch2=self.patch_size)
        k_patch = rearrange(k, 'b c t (h patch1) (w patch2) -> b c t h w patch1 patch2', patch1=self.patch_size,
                            patch2=self.patch_size)
        q_fft = torch.fft.rfft2(q_patch.float())
        k_fft = torch.fft.rfft2(k_patch.float())

        out = q_fft * k_fft

        out = torch.fft.irfft2(out, s=(self.patch_size, self.patch_size))
        out = rearrange(out, 'b c t h w patch1 patch2 -> b c t (h patch1) (w patch2)', patch1=self.patch_size,
                        patch2=self.patch_size)
        # print(out.shape)
        out = torch.fft.rfft2(out)
        # print(out.shape)
        out = out * self.spatial_fft
        out = torch.fft.irfft2(out,s=(self.fh,self.fw))
        
        out = torch.fft.rfft(out,dim=2) # b,c,t//2+1,h,w
        out = out * self.temporal_fft
        out = torch.fft.irfft(out,dim=2) # b.c,t,h,w
        out = self.norm(out)

        output = v * out
        output = self.project_out(output)

        return output

##########################################################################
class TransformerBlock(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias', att=True,ft=160,fh=128,fw=128,dropout_rate=0.6):
        super(TransformerBlock, self).__init__()

        self.att = att
        if self.att:
            self.norm1 = LayerNorm(dim, LayerNorm_type)
            self.attn = FSAS(dim, bias,ft,fh,fw)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = DFFN(dim, ffn_expansion_factor, bias,ft)
        self.dropout2 = nn.Dropout(dropout_rate)

    def forward(self, x):
        if self.att:
            x = x + self.dropout1(self.attn(self.norm1(x)))

        x = x + self.dropout2(self.ffn(self.norm2(x)))

        return x

class Cross_TransformerBlock(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias', att=True,ft=160,fh=128,fw=128,dropout_rate=0.5):
        super(Cross_TransformerBlock, self).__init__()

        self.att = att
        if self.att:
            self.norm1 = LayerNorm(dim, LayerNorm_type)
            self.attn = Cross_FSAS(dim, bias,ft,fh,fw)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = DFFN(dim, ffn_expansion_factor, bias,ft)
        self.dropout2 = nn.Dropout(dropout_rate)

    def forward(self, x, x_1):
        if self.att:
            x = x + self.dropout1(self.attn(self.norm1(x),self.norm1(x_1)))

        x = x + self.dropout2(self.ffn(self.norm2(x)))

        return x

class Fuse(nn.Module):
    def __init__(self, n_feat):
        super(Fuse, self).__init__()
        self.n_feat = n_feat
        self.att_channel = TransformerBlock(dim=n_feat * 2)

        self.conv = nn.Conv2d(n_feat * 2, n_feat * 2, 1, 1, 0)
        self.conv2 = nn.Conv2d(n_feat * 2, n_feat * 2, 1, 1, 0)

    def forward(self, enc, dnc):
        x = self.conv(torch.cat((enc, dnc), dim=1))
        x = self.att_channel(x)
        x = self.conv2(x)
        e, d = torch.split(x, [self.n_feat, self.n_feat], dim=1)
        output = e + d

        return output


##########################################################################
## Overlapped video stem patch embedding with mluti scale conv
    
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=768, patch_size=(4,4,4)):
        super(OverlapPatchEmbed, self).__init__()
        self.Stem0 = nn.Sequential(
            nn.Conv3d(in_c, embed_dim//4, [1, 5, 5], stride=1, padding=[0,2,2]),
            nn.BatchNorm3d(embed_dim//4),
            nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 2, 2), stride=(1, 2, 2)),
        )
        
        self.Stem1 = nn.Sequential(
            nn.Conv3d(embed_dim//4, embed_dim//2, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(embed_dim//2),
            nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 2, 2), stride=(1, 2, 2)),
        )
        self.Stem2 = nn.Sequential(
            nn.Conv3d(embed_dim//2, embed_dim, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(embed_dim),
            nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 2, 2), stride=(1, 2, 2)),
        )
        self.patch_embedding = nn.Conv3d(embed_dim,embed_dim,kernel_size=patch_size,stride=patch_size)


    def forward(self, x):
        x = self.Stem0(x)
        x = self.Stem1(x)
        x = self.Stem2(x)
        x = self.patch_embedding(x)
        return x


##########################################################################
## Resizing modules
class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=False),
                                  nn.Conv2d(n_feat, n_feat * 2, 3, stride=1, padding=1, bias=False))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                                  nn.Conv2d(n_feat, n_feat // 2, 3, stride=1, padding=1, bias=False))

    def forward(self, x):
        return self.body(x)


##########################################################################
##---------- FFTformer -----------------------
class fftformer(nn.Module):
    def __init__(self,
                 in_channels=3,
                 dim=48,
                 patches=4,
                 num_layers=12,
                 image_size=(160,128,128),
                 frame=160,
                 ffn_expansion_factor=3,
                 bias=False,
                 ):
        super(fftformer, self).__init__()
        self.image_size = image_size
        self.num_layers = num_layers
        self.frame = frame
        self.patches = as_tuple(patches)

        self.patch_embed = OverlapPatchEmbed(in_channels, dim,patch_size=self.patches) # B,3,160,128,128 -> B,64,160,32,32 -> B,64,40,8,8
        self.patch_embed1 = OverlapPatchEmbed(in_channels, dim,patch_size=self.patches) # B,3,160,128,128 -> B,64,160,32,32 -> B,64,40,8,8
        ft = self.image_size[0]//self.patches[0]
        fh = self.image_size[1]//self.patches[1]//8
        fw = self.image_size[2]//self.patches[2]//8
        self.fft_transformer1 = nn.Sequential(*[
            TransformerBlock(dim=dim, ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias,ft=ft,fh=fh,fw=fw) for i in range(num_layers//3)])
        self.fft_transformer2 = nn.Sequential(*[
            TransformerBlock(dim=dim, ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias,ft=ft,fh=fh,fw=fw) for i in range(num_layers//3)])
        self.fft_transformer3 = nn.Sequential(*[
            TransformerBlock(dim=dim, ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias,ft=ft,fh=fh,fw=fw) for i in range(num_layers//3)])
        
        self.cross_fft_transformer1 = nn.ModuleList([
            Cross_TransformerBlock(dim=dim, ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias,ft=ft,fh=fh,fw=fw) for i in range(num_layers//3)])
        self.cross_fft_transformer2 = nn.ModuleList([
            Cross_TransformerBlock(dim=dim, ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias,ft=ft,fh=fh,fw=fw) for i in range(num_layers//3)])
        self.cross_fft_transformer3 = nn.ModuleList([
            Cross_TransformerBlock(dim=dim, ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias,ft=ft,fh=fh,fw=fw) for i in range(num_layers//3)])
        
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=(2,1,1)),
            nn.Conv3d(2*dim, 2*dim, [3, 1, 1], stride=1, padding=(1,0,0)),   
            nn.BatchNorm3d(2*dim),
            nn.ELU(),
        )
        self.upsample2 = nn.Sequential(
            nn.Upsample(scale_factor=(2,1,1)),
            nn.Conv3d(2*dim, dim, [3, 1, 1], stride=1, padding=(1,0,0)),   
            nn.BatchNorm3d(dim),
            nn.ELU(),
        )
        self.ConvBlockLast = nn.Conv1d(dim, 1, 1,stride=1, padding=0)

    @torch.no_grad()
    def init_weights(self):
        def _init(m):
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            
        self.apply(_init)

    def forward(self, x):
        B,C,D,H,W = x.shape
        x_t1 = torch.cat([x[:,:,1:,:,:],x[:,:,D-1:,:,:]],2)
        x_diff = x_t1 - x
        x = self.patch_embed(x) # B,3,160,128,128 -> B,64,160,32,32 -> B,64,40,8,8
        x_diff = self.patch_embed1(x_diff)
        # print("after patch embed:",x.shape)
        x1 = self.fft_transformer1(x)
        x1_diff = x_diff
        for layer in self.cross_fft_transformer1:
            x1_diff = layer(x1_diff,x)
        # print("after first transformer:",x1.shape)
        x2 = self.fft_transformer2(x1)
        x2_diff = x1_diff
        for layer in self.cross_fft_transformer2:
            x2_diff = layer(x2_diff,x1)
        # print("after second transformer:",x2.shape)
        x3 = self.fft_transformer3(x2) # B,64,40,4,4
        # print("after third transformer:",x3.shape)
        x3_diff = x2_diff
        for layer in self.cross_fft_transformer3:
            x3_diff = layer(x3_diff,x2)
        x_fuse = torch.cat((x3,x3_diff),dim=1)
        x_up1 = self.upsample(x_fuse) # B,64,80,,4,4
        # print("after upsample1:",x_up1.shape)
        x_up2 = self.upsample2(x_up1) # B,64,160,4,4
        # print("after upsample2:",x_up2.shape)
        features_last = torch.mean(x_up2,3)     # x [B, 32, 160, 4]  
        features_last = torch.mean(features_last,3)     # x [B, 32, 160]    
        # print("after mean:",features_last.shape)
        rPPG = self.ConvBlockLast(features_last)    # x [B, 1, 160]
        rPPG = rPPG.squeeze(1)
        # print("final rPPG:",rPPG.shape)
        return rPPG
    
if __name__ == "__main__":
    # 模拟输入
    import time
    input = torch.randn((15,3,160,128,128))
    input = input.cuda(0)

    # 模型
    model = fftformer(in_channels=3,dim=48,image_size=(160,128,128))
    model = model.cuda(0)

    # 确保同步
    torch.cuda.synchronize()

    # 运行多次并取平均，避免单次波动
    num_trials = 20
    total_time = 0

    for _ in range(num_trials):
        # 强制同步
        torch.cuda.synchronize()

        # 记录开始时间
        start_time = time.perf_counter()

        # 推理
        output = model(input)

        # 强制同步
        torch.cuda.synchronize()

        # 记录结束时间
        end_time = time.perf_counter()

        # 累加推理时间
        total_time += (end_time - start_time)

    # 计算平均推理时间
    avg_time = total_time / num_trials

    print(f"平均推理延迟: {avg_time * 1000:.6f} 毫秒")  # 转为毫秒
# 平均推理延迟: 291.495936 毫秒 10 平均推理延迟: 320.769869 毫秒 15
# if __name__ == "__main__":
#     input = torch.randn((10,3,160,128,128))
#     input = input.cuda(0)
#     model = fftformer(in_channels=3,dim=48,image_size=(160,128,128))
#     model = model.cuda(0)
#     import time
#     start_time = time.time()
#     output = model(input)
#     end_time = time.time()
#     print(f"操作耗时: {end_time - start_time} 秒")
    # model = fftformer()
    # from ptflops import get_model_complexity_info
    # print(get_model_complexity_info(model,(3,160,128,128), print_per_layer_stat=True))
    # print(model)
    # model = model.cuda(0)
    # print(model)
    # total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # print(f"Total trainable parameters: {total_params}")
    # print(model.parameters)
    # model = Cross_TransformerBlock(dim=48).cuda(0)
    # input = torch.randn((4,48,16,4,4)).cuda(0)
    # model(input,input)