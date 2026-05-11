import torch
from config import config as args
from models.SGF_model import SGF
from modules.dataloaders import MyDataLoader
from modules.loss import compute_loss
from modules.metrics import compute_scores
from modules.optimizers import build_optimizer, build_lr_scheduler
from modules.medical_tokenizers import Tokenizer
from modules.predicter import Predictor

# 额外创建的
def predict_reports():
    # 加载训练好的模型
    tokenizer = Tokenizer(args)
    model = SGF(args, tokenizer)
    
    # 如果有预训练模型，加载它
    if hasattr(args, 'models') and args.models:
        checkpoint = torch.load(args.models, map_location='cpu')
        model.load_state_dict(checkpoint['state_dict'])
        print(f"加载预训练模型: {args.models}")
    
    test_dataloader = MyDataLoader(args, tokenizer, split='test', shuffle=False)
    
    criterion = compute_loss
    metrics = compute_scores
    optimizer = build_optimizer(args, model)
    lr_scheduler = build_lr_scheduler(args, optimizer)

    # 创建预测器并生成报告
    predictor = Predictor(model, criterion, metrics, optimizer, args, lr_scheduler, test_dataloader)
    predictor.train()

if __name__ == '__main__':
    predict_reports()