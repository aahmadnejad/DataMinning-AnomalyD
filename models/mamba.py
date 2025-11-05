import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class S4DKernel(nn.Module):
    def __init__(self, H, N=64, dt_min=0.001, dt_max=0.1, lr=None):
        super().__init__()
        
        self.H = H
        self.N = N
        
        self.log_dt = nn.Parameter(
            torch.log(dt_min + (dt_max - dt_min) * torch.rand(H))
        )
        
        self.A_real = nn.Parameter(torch.randn(H, N//2))
        self.A_imag = nn.Parameter(torch.randn(H, N//2))
        
        self.B_real = nn.Parameter(torch.randn(H, N//2))
        self.B_imag = nn.Parameter(torch.randn(H, N//2))
        
        self.C_real = nn.Parameter(torch.randn(H, N//2))
        self.C_imag = nn.Parameter(torch.randn(H, N//2))
        
        self.D = nn.Parameter(torch.randn(H))
        
    def forward(self, L):
        dt = torch.exp(self.log_dt)
        
        A = -torch.exp(self.A_real) + 1j * self.A_imag
        B = self.B_real + 1j * self.B_imag
        C = self.C_real + 1j * self.C_imag
        
        k = torch.zeros(self.H, L, device=A.device, dtype=torch.float32)
        
        for h in range(self.H):
            t = torch.arange(L, device=A.device, dtype=torch.float32) * dt[h]
            omega = torch.exp(A[h].unsqueeze(1) * t.unsqueeze(0))
            k_complex = (omega * (B[h] * C[h]).unsqueeze(1)).sum(0)
            k[h] = k_complex.real
            
        return k

class S4D(nn.Module):
    def __init__(self, d_model, d_state=64, dropout=0.0, bidirectional=False):
        super().__init__()
        
        self.h = d_model
        self.n = d_state
        self.bidirectional = bidirectional
        
        self.D = nn.Parameter(torch.randn(self.h))
        
        self.s4d_kernel = S4DKernel(self.h, self.n)
        
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        
    def forward(self, u):
        B, L, H = u.shape
        u = u.transpose(-1, -2)  # [B, H, L]
        
        k = self.s4d_kernel(L)  # [H, L]
        
        # Ensure k has the same batch dimension as u
        k = k.unsqueeze(0).expand(B, -1, -1)  # [B, H, L]
        
        k_f = torch.fft.rfft(k, n=2*L, dim=-1)
        u_f = torch.fft.rfft(u, n=2*L, dim=-1)
        
        y_f = u_f * k_f
        y = torch.fft.irfft(y_f, n=2*L, dim=-1)[..., :L]
        
        y = y + u * self.D.unsqueeze(0).unsqueeze(-1)  # [B, H, L]
        
        if self.bidirectional:
            k_b = torch.flip(k, dims=[-1])
            u_b = torch.flip(u, dims=[-1])
            
            k_b_f = torch.fft.rfft(k_b, n=2*L, dim=-1)
            u_b_f = torch.fft.rfft(u_b, n=2*L, dim=-1)
            
            y_b_f = u_b_f * k_b_f
            y_b = torch.fft.irfft(y_b_f, n=2*L, dim=-1)[..., :L]
            y_b = torch.flip(y_b, dims=[-1])
            
            y = (y + y_b) / 2
        
        return y.transpose(-1, -2)  # [B, L, H]

class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=64, d_conv=4, expand=2, dropout=0.0):
        super().__init__()
        
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * d_model)
        
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            bias=True,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        
        self.x_proj = nn.Linear(self.d_inner, d_state + d_state + d_model, bias=False)
        self.dt_proj = nn.Linear(d_state, self.d_inner, bias=True)
        
        self.s4d = S4D(self.d_inner, d_state, dropout)
        
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        b, l, d = x.shape
        
        x_and_res = self.in_proj(x)
        x, res = x_and_res.split(split_size=[self.d_inner, self.d_inner], dim=-1)
        
        x = x.transpose(-1, -2)
        x = self.conv1d(x)[:, :, :l]
        x = x.transpose(-1, -2)
        
        x = F.silu(x)
        
        x = self.s4d(x)
        
        x = x * F.silu(res)
        
        x = self.out_proj(x)
        return x

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
        
    def forward(self, x):
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
        return output

class Mamba(nn.Module):
    def __init__(self, input_dim, d_model=512, d_state=64, d_conv=4, expand=2, 
                 n_layers=6, dropout=0.0):
        super().__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        
        self.embedding = nn.Linear(input_dim, d_model)
        
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'norm': RMSNorm(d_model),
                'mamba': MambaBlock(d_model, d_state, d_conv, expand, dropout)
            })
            for _ in range(n_layers)
        ])
        
        self.norm_f = RMSNorm(d_model)
        self.output_projection = nn.Linear(d_model, input_dim)
        
    def forward(self, x):
        x = self.embedding(x)
        
        for layer in self.layers:
            residual = x
            x = layer['norm'](x)
            x = layer['mamba'](x)
            x = x + residual
            
        x = self.norm_f(x)
        x = self.output_projection(x)
        
        return x