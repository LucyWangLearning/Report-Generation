import torch
import torch.nn as nn
import torchvision.models as models

# ==========================================================
# 🚀 纯正的 2D CBAM 注意力机制 (通道注意力 + 空间注意力)
# ==========================================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc1   = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2   = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class CBAM(nn.Module):
    def __init__(self, planes):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(planes)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = self.ca(x) * x
        x = self.sa(x) * x
        return x
# ==========================================================

class VisualExtractor(nn.Module):
    def __init__(self, args):
        super(VisualExtractor, self).__init__()
        self.cov1x1 = nn.Conv2d(in_channels=2048, out_channels=args.nhidden, kernel_size=(1, 1))
        self.visual_extractor = args.visual_extractor
        self.pretrained = args.visual_extractor_pretrained

        # 1. 骨干网络
        model = getattr(models, self.visual_extractor)(pretrained=self.pretrained)
        modules = list(model.children())[:-2]
        self.model = nn.Sequential(*modules)
        
        # 🌟 2. 核心植入：纯正的 2D CBAM！
        self.cbam = CBAM(planes=2048)

        self.avg_fnt = torch.nn.AvgPool2d(kernel_size=7, stride=1, padding=0)
        if self.pretrained is True: print('first init the imagenet pretrained!')

    def forward(self, images):
        # 1. ResNet 提取原始 2D 特征图 [Batch, 2048, H, W]
        patch_feats = self.model(images)
        
        # 2. 🛡️ 用 2D CBAM 直接在空间和通道层面进行像素级净化！
        patch_feats = self.cbam(patch_feats)

        # 3. 后续正常的特征变换 (降维、展平)
        att_feat_it = self.cov1x1(patch_feats)
        avg_feat_it = self.avg_fnt(att_feat_it).squeeze().reshape(-1, att_feat_it.size(1))

        avg_feats = self.avg_fnt(patch_feats).squeeze().reshape(-1, patch_feats.size(1))
        batch_size, feat_size, _, _ = patch_feats.shape
        patch_feats = patch_feats.reshape(batch_size, feat_size, -1).permute(0, 2, 1)
        
        # 返回给 SGF_model.py 的所有特征，现在都已经自带“降噪光环”了！
        return patch_feats, avg_feats, att_feat_it, avg_feat_it