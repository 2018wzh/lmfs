"""Course reference transcribed for tests; never imported by submission code."""

import math

import torch
import torch.nn.functional as F


def attention_block(x, weights, heads):
    b, n, d = x.shape
    h = F.layer_norm(x, (d,), weights['ln1.weight'], weights['ln1.bias'])
    q, k, v = (F.linear(h, weights[f'attn.{kind}_proj.weight']).reshape(b, n, heads, d // heads).transpose(1, 2)
               for kind in ('q', 'k', 'v'))
    p = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(d // heads), dim=-1)
    value = (p @ v).transpose(1, 2).reshape(b, n, d)
    residual = x + F.linear(value, weights['attn.out_proj.weight'])
    h = F.layer_norm(residual, (d,), weights['ln2.weight'], weights['ln2.bias'])
    h = F.gelu(F.linear(h, weights['ffn.fc1.weight']))
    return residual + F.linear(h, weights['ffn.fc2.weight'])


def eight_layer_mlp(x, weights):
    for i in range(8):
        x = F.gelu(F.linear(x, weights[f'linears.{i}.weight']))
    return x


def result_arrays(task, data, heads=16):
    inputs = {k: v.detach().to(dtype=torch.float64).requires_grad_() for k, v in data.items()}
    x = inputs.pop('x')
    y = attention_block(x, inputs, heads) if task == 'tp' else eight_layer_mlp(x, inputs)
    (y.sum() * (1 if task == 'tp' else 1000)).backward()
    return {'out': y.detach().float(), **{k + '_grad': v.grad.float() for k, v in inputs.items()}}, x.grad.float()
