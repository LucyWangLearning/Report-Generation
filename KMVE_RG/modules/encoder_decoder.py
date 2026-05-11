from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .Generator import pack_wrapper, GenModel

def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

# 🌟 修改 1：注意力核心函数接受强行注入的空间偏置 (spatial_bias)
def attention(query, key, value, mask=None, dropout=None, spatial_bias=None):
    d_k = query.size(-1)
    # 计算最原始的的注意力得分矩阵
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    
    # 🌟在 Softmax (概率压平) 之前，强制叠加上帝视角的空间偏置！
    if spatial_bias is not None:
        scores = scores + spatial_bias
        
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
        
    # 算上偏置后，再进行概率压平，合法且霸道
    p_attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn

def subsequent_mask(size):
    attn_shape = (1, size, size)
    subsequent_mask = np.triu(np.ones(attn_shape), k=1).astype('uint8')
    return torch.from_numpy(subsequent_mask) == 0

# ================== 🚀 核心大招：实体门控先验记忆网络 + 空间强制偏置 ==================
class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1, use_memory=False, num_memory_slots=40):
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        self.prior_scale = nn.Parameter(torch.tensor(0.2))
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)
        
        self.use_memory = use_memory
        if self.use_memory:
            self.num_slots = num_memory_slots
            self.mk = nn.Parameter(torch.Tensor(1, self.num_slots, d_model))
            self.mv = nn.Parameter(torch.Tensor(1, self.num_slots, d_model))
            nn.init.normal_(self.mk, 0, 1 / math.sqrt(d_model))
            nn.init.normal_(self.mv, 0, 1 / math.sqrt(d_model))
            
            # 实体到40个记忆槽的控制阀门
            self.entity_gate = nn.Linear(19, self.num_slots)
            
            # 🌟 重构：将偏置生成器改为“显著性权重生成器 (Salience Weight Generator)”
            self.salience_generator = nn.Sequential(
                nn.Linear(19, 256),
                nn.ReLU(),
                nn.Linear(256, 98), 
                nn.Sigmoid()  # 👈 核心数学修改：必须压平到 0~1 之间，代表“重要性系数”
            )

    def forward(self, query, key, value, mask=None, kmve_output=None):
        if mask is not None:
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)

        # 线性映射并分头
        query, key, value = [l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
                             for l, x in zip(self.linears[:3], (query, key, value))]

        if self.use_memory:
            mk = self.mk.expand(nbatches, -1, -1)
            mv = self.mv.expand(nbatches, -1, -1)
            
            if kmve_output is not None:
                # 1. 记忆槽门控机制（保持不变，这部分逻辑是对的）
                entity_probs = torch.sigmoid(kmve_output)
                gate = torch.sigmoid(self.entity_gate(entity_probs)) 
                gate = gate.unsqueeze(-1) 
                mk = mk * gate
                mv = mv * gate
                
                # 🌟 2. 核心补丁：加上 0.4 的静噪门！
                confident_probs = entity_probs * (entity_probs > 0.4).float()

                # 提取图像图块的显著性权重
                salience_weight = self.salience_generator(confident_probs)

                # 🌟 2. 提取图像图块的显著性权重: [Batch, 98]
                #salience_weight = self.salience_generator(entity_probs)
                
                # 广播维度以适配多头的 Key 和 Value: [Batch, 1(头), 98, 1(特征维)]
                salience_weight = salience_weight.unsqueeze(1).unsqueeze(-1)
                
                # 🌟 3. 核心大招：特征级残差调制 (Feature-level Residual Modulation)
                # (1.0 + weight) 意味着：正常区域权重为 1（保留原样），病灶区域权重趋近 2（特征幅值翻倍响亮！）
                # 注意：此时的 key 和 value 长度刚好是 98，还没拼接记忆槽，时机完美！
                dynamic_scale = torch.clamp(self.prior_scale, min=0.1, max=1.0) * salience_weight
                key = key * (1.0 + dynamic_scale)
                value = value * (1.0 + dynamic_scale)
            
            mk = mk.view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            mv = mv.view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            
            # 4. 把被高亮过的图像特征，和先验记忆槽拼接起来
            key = torch.cat([key, mk], dim=2)
            value = torch.cat([value, mv], dim=2)
            
            if mask is not None:
                memory_mask = torch.ones(mask.size(0), mask.size(1), mask.size(2), self.num_slots, 
                                         dtype=mask.dtype, device=mask.device)
                mask = torch.cat([mask, memory_mask], dim=-1)

        # 🌟 5. 底层 attention 回归最纯粹的计算，去掉了 spatial_bias 那个毒瘤参数！
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout) # 注意：底层 attention 函数里的 spatial_bias 可以删了
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)
# =========================================================================

class Transformer(nn.Module):
    def __init__(self, encoder, decoder, src_embed, tgt_embed):
        super(Transformer, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed

    def forward(self, src, tgt, src_mask, tgt_mask, kmve_output=None):
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask, kmve_output=kmve_output)

    def encode(self, src, src_mask):
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, hidden_states, src_mask, tgt, tgt_mask, kmve_output=None):
        memory = None
        return self.decoder(self.tgt_embed(tgt), hidden_states, src_mask, tgt_mask, memory, kmve_output=kmve_output)

class Encoder(nn.Module):
    def __init__(self, layer, N):
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.d_model)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

class EncoderLayer(nn.Module):
    def __init__(self, d_model, self_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(d_model, dropout), 2)
        self.d_model = d_model 

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)

class SublayerConnection(nn.Module):
    def __init__(self, d_model, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))

class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.gamma = nn.Parameter(torch.ones(features))
        self.beta = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta

class Decoder(nn.Module):
    def __init__(self, layer, N):
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.d_model)

    def forward(self, x, hidden_states, src_mask, tgt_mask, memory, kmve_output=None):
        for layer in self.layers:
            x = layer(x, hidden_states, src_mask, tgt_mask, memory, kmve_output=kmve_output)
        return self.norm(x)

class DecoderLayer(nn.Module):
    def __init__(self, d_model, self_attn, src_attn, feed_forward, dropout):
        super(DecoderLayer, self).__init__()
        self.d_model = d_model 
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(d_model, dropout), 3)

    def forward(self, x, hidden_states, src_mask, tgt_mask, memory, kmve_output=None):
        m = hidden_states
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        
        # 仅在交叉注意力中传入 16维信号，去控制 Memory！
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask, kmve_output=kmve_output))
        
        return self.sublayer[2](x, self.feed_forward)

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))

class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        super(Embeddings, self).__init__()
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

class EncoderDecoder(GenModel):

    def make_model(self, tgt_vocab):
        c = copy.deepcopy
        
        attn = MultiHeadedAttention(self.num_heads, self.d_model)
        # 开启增强版交叉注意力
        cross_attn = MultiHeadedAttention(self.num_heads, self.d_model, use_memory=True, num_memory_slots=40)
        ff = PositionwiseFeedForward(self.d_model, self.d_ff, self.dropout)
        position = PositionalEncoding(self.d_model, self.dropout)
        
        model = Transformer(
            Encoder(EncoderLayer(self.d_model, c(attn), c(ff), self.dropout), self.num_layers),
            Decoder(
                DecoderLayer(self.d_model, c(attn), cross_attn, c(ff), self.dropout),
                self.num_layers),
            lambda x: x,
            nn.Sequential(Embeddings(self.d_model, tgt_vocab), c(position)))
            
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        return model

    def __init__(self, args, tokenizer):
        super(EncoderDecoder, self).__init__(args, tokenizer)
        self.args = args
        self.num_layers = args.num_layers
        self.d_model = args.d_model
        self.d_ff = args.d_ff
        self.num_heads = args.num_heads
        self.dropout = args.dropout
        tgt_vocab = self.vocab_size + 1
        self.model = self.make_model(tgt_vocab)
        self.logit = nn.Linear(args.d_model, tgt_vocab)

    # 🌟 拦截 kwargs 中的 kmve_output 信号，防止丢失
    def forward(self, *args, **kwargs):
        if 'kmve_output' in kwargs:
            self.current_kmve = kwargs.pop('kmve_output')
        return super(EncoderDecoder, self).forward(*args, **kwargs)

    def _prepare_feature(self, fc_feats, att_feats, att_masks):
        att_feats, seq, att_masks, seq_mask = self._prepare_feature_forward(att_feats, att_masks)
        memory = self.model.encode(att_feats, att_masks)
        return fc_feats[..., :1], att_feats[..., :1], memory, att_masks

    def _prepare_feature_forward(self, att_feats, att_masks=None, seq=None):
        att_feats, att_masks = self.clip_att(att_feats, att_masks)
        att_feats = pack_wrapper(self.att_embed, att_feats, att_masks)

        if att_masks is None:
            att_masks = att_feats.new_ones(att_feats.shape[:2], dtype=torch.long)
        att_masks = att_masks.unsqueeze(-2)
        if seq is not None:
            seq = seq[:, :-1]
            seq_mask = (seq.data > 0)
            seq_mask[:, 0] += True
            seq_mask = seq_mask.unsqueeze(-2)
            seq_mask = seq_mask & subsequent_mask(seq.size(-1)).to(seq_mask)
        else:
            seq_mask = None
        return att_feats, seq, att_masks, seq_mask

    def _forward(self, fc_feats, att_feats, seq, att_masks=None):
        att_feats, seq, att_masks, seq_mask = self._prepare_feature_forward(att_feats, att_masks, seq)
        # 将拦截到的信号向下传递
        out = self.model(att_feats, seq, att_masks, seq_mask, kmve_output=getattr(self, 'current_kmve', None))
        outputs = F.log_softmax(self.logit(out), dim=-1)
        return outputs, out

    def core(self, it, memory, state, mask):
        if len(state) == 0:
            ys = it.unsqueeze(1)
        else:
            ys = torch.cat([state[0][0], it.unsqueeze(1)], dim=1)
            
        # 🌟 完美处理 Beam Search 时的维度膨胀！
        kmve = getattr(self, 'current_kmve', None)
        if kmve is not None:
            B_beam = memory.shape[0]
            B = kmve.shape[0]
            if B_beam > B:
                beam_size = B_beam // B
                # 动态把 kmve_output 复制 beam_size 份以匹配内存维度
                kmve = kmve.unsqueeze(1).repeat(1, beam_size, 1).view(B_beam, -1)
                
        out = self.model.decode(memory, mask, ys, subsequent_mask(ys.size(1)).to(memory.device), kmve_output=kmve)
        return out[:, -1], [ys.unsqueeze(0)]