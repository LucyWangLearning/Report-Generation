import torch

def build_optimizer(args, model):
    # 1. 获取预训练视觉特征提取器 (ResNet) 的参数，使用较小的学习率 lr_ve
    # 🚀 修复：必须精确到 model.visual_extractor.model！不要把 .cbam 卷进去！
    ve_params = list(map(id, model.visual_extractor.model.parameters()))
    
    # 2. 利用 filter，将除了 ResNet 之外的所有参数自动收集起来。
    # 这将完美包含: Decoder 网络、新增的视角身份、视觉映射层(vision_proj)，
    # 以及极其关键的、需要高学习率的 CBAM 模块！
    ed_params = filter(lambda x: id(x) not in ve_params, model.parameters())
    
    # 3. 组装优化器
    optimizer = getattr(torch.optim, args.optim)(
        [
            {'params': model.visual_extractor.model.parameters(), 'lr': args.lr_ve}, # 👈 这里也同步改为 .model
            {'params': ed_params, 'lr': args.lr_ed}
        ],
        weight_decay=args.weight_decay,
        amsgrad=args.amsgrad
    )
    return optimizer


def build_lr_scheduler(args, optimizer):
    lr_scheduler = getattr(torch.optim.lr_scheduler, args.lr_scheduler)(optimizer, args.step_size, args.gamma)
    return lr_scheduler