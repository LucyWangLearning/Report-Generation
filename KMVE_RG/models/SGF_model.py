import torch
import torch.nn as nn
import numpy as np
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from modules.visual_extractor import VisualExtractor
from modules.encoder_decoder import EncoderDecoder
from torch.autograd import Variable

# =====================================================================
# 🌟 多视角协同注意力层 (Multi-view Co-Attention) 
# =====================================================================
class MultiViewCoAttention(nn.Module):
    def __init__(self, embed_dim=2048, num_heads=8, dropout=0.1):
        super(MultiViewCoAttention, self).__init__()
        self.cross_attn_12 = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn_21 = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn1 = nn.Sequential(nn.Linear(embed_dim, embed_dim * 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(embed_dim * 2, embed_dim))
        self.ffn2 = nn.Sequential(nn.Linear(embed_dim, embed_dim * 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(embed_dim * 2, embed_dim))
        self.norm_ffn1 = nn.LayerNorm(embed_dim)
        self.norm_ffn2 = nn.LayerNorm(embed_dim)

    def forward(self, feat1, feat2):
        attn_out_1, _ = self.cross_attn_12(query=feat1, key=feat2, value=feat2)
        attn_out_2, _ = self.cross_attn_21(query=feat2, key=feat1, value=feat1)
        out1 = self.norm_ffn1(self.norm1(feat1 + attn_out_1) + self.ffn1(self.norm1(feat1 + attn_out_1)))
        out2 = self.norm_ffn2(self.norm2(feat2 + attn_out_2) + self.ffn2(self.norm2(feat2 + attn_out_2)))
        return out1, out2

class SGF(nn.Module):
    def __init__(self, args, tokenizer):
        super(SGF, self).__init__()
        self.args = args
        self.tokenizer = tokenizer
        self.visual_extractor = VisualExtractor(args)
        self.encoder_decoder = EncoderDecoder(args, tokenizer)
        
        self.view_embed_0 = nn.Parameter(torch.randn(1, 1, args.d_vf) * 0.02)
        self.view_embed_1 = nn.Parameter(torch.randn(1, 1, args.d_vf) * 0.02)
        
        # 实例化协同注意力
        self.co_attention = MultiViewCoAttention(embed_dim=args.d_vf)
        
# 🚀 修改为 768 维！完美匹配 SentenceBERT 底层词向量的维度
        self.vision_proj = nn.Linear(args.d_vf, 768)
        
# 🌟 Model 核心：加入 19 维临床实体分类头！
        self.classfication_layers = nn.Sequential(
            nn.Linear(args.d_vf, 512),
            nn.ReLU(),
            nn.Linear(512, 19)
        )
        print('vocabulary size:', self.tokenizer.get_vocab_size())

    def __str__(self):
        model_parameters = filter(lambda p: p.requires_grad, self.parameters())
        params = sum([np.prod(p.size()) for p in model_parameters])
        return super().__str__() + '\nTrainable parameters: {}'.format(params)

    def forward(self, images, targets=None, mode='train'):
        att_feats_0, fc_feats_0, _, _ = self.visual_extractor(images[:, 0])
        att_feats_1, fc_feats_1, _, _ = self.visual_extractor(images[:, 1])
        
        # 打上身份烙印
        att_feats_0 = att_feats_0 + self.view_embed_0
        att_feats_1 = att_feats_1 + self.view_embed_1
        
        # 🧠 协同互查，提取精华差异
        att_feats_0_co, att_feats_1_co = self.co_attention(att_feats_0, att_feats_1)
        
        fc_feats = torch.cat((fc_feats_0, fc_feats_1), dim=1)
        att_feats = torch.cat((att_feats_0_co, att_feats_1_co), dim=1)
        
        # 🚨 关键修改：不再 mean 池化！保留 [Batch, 98, 2048]
        # 直接经过线性层，变成 [Batch, 98, 512] 的微观图块特征！
        patch_vision_feats = self.vision_proj(att_feats) 
        
# 🌟 提取全局特征，喂给 16维多标签分类器进行安全审查
        # 提取全局视觉特征
        global_vision_feat = att_feats.mean(dim=1)
        # 🚀 加上 .detach()！阻断重罚梯度对底层 ResNet 的反噬！
        kmve_output = self.classfication_layers(global_vision_feat.detach())
        
        # ====== 必须修改所有的 return，把 kmve_output 传出去 ======
        if mode == 'train':
            # 🚀 关键修改：把 kmve_output 传给 encoder_decoder 作为门控信号！
            output, _ = self.encoder_decoder(fc_feats, att_feats, targets, mode='forward', kmve_output=kmve_output)
            return output, patch_vision_feats, kmve_output
        elif mode == 'sample':
            # 🚀 传给 Decoder！
            output, _ = self.encoder_decoder(fc_feats, att_feats, mode='sample', kmve_output=kmve_output)
            return output, patch_vision_feats, kmve_output
        elif mode == 'evaluate':
            # 🚀 传给 Decoder！
            output, first_sentence, first_attmap, first_sentence_probs = \
                self.encoder_decoder(fc_feats, att_feats, mode='evaluate', kmve_output=kmve_output)
            return output, patch_vision_feats, kmve_output, first_sentence, first_attmap, first_sentence_probs
        else:
            raise ValueError