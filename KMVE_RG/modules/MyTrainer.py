import os
from abc import abstractmethod
import time
import torch
import torch.nn as nn
import pandas as pd
from numpy import inf
import numpy as np
import warnings
from sentence_transformers import SentenceTransformer, util
from torch.nn import functional as F
from tqdm import tqdm

warnings.filterwarnings("ignore")
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# =====================================================================
# 🚀 核心重构：带 Mask 保护的 Sinkhorn 最优传输 (OT) 算法
# =====================================================================
def compute_sinkhorn_loss(patch_feats, word_feats, word_mask, eps=0.1, n_iters=5):
    """
    patch_feats: [Batch, N(98), Dim(768)] - 视觉微观图块
    word_feats:  [Batch, M, Dim(768)] - 文本单词特征
    word_mask:   [Batch, M] - 单词掩码 (1为有效词，0为[PAD]填充符)
    """
    # 1. 归一化特征，算余弦相似度矩阵
    patch_norm = F.normalize(patch_feats, p=2, dim=-1)
    word_norm = F.normalize(word_feats, p=2, dim=-1)
    sim_matrix = torch.bmm(patch_norm, word_norm.transpose(1, 2)) # [B, N, M]
    
    # Cost 矩阵：越相似 Cost 越小
    C = 1.0 - sim_matrix
    
    # 🌟 核心保护 1：把 [PAD] 的代价设为正无穷，阻断图像向空白符的传输！
    mask = word_mask.unsqueeze(1).bool() # [B, 1, M]
    C = C.masked_fill(~mask, float('inf'))
    
    b, n, m = C.shape
    mu = torch.empty(b, n, dtype=torch.float, requires_grad=False, device=C.device).fill_(1.0 / n)
    
    # 🌟 核心保护 2：文本的边缘分布 nu 只在“有效单词”上平均，[PAD] 的概率直接设为 0
    valid_lens = word_mask.sum(dim=1, keepdim=True).float() + 1e-8
    nu = word_mask.float() / valid_lens # [B, M]
    
    # 稳定版 Sinkhorn 迭代
    K = torch.exp(-C / eps) 
    # 因为 C 中 [PAD] 为 inf，所以 K 中对应的位置就是 0，天然斩断了传输路径
    
    u = torch.empty(b, n, dtype=torch.float, requires_grad=False, device=C.device).fill_(1.0 / n)
    
    for _ in range(n_iters):
        v = nu / (torch.bmm(K.transpose(1, 2), u.unsqueeze(-1)).squeeze(-1) + 1e-8)
        u = mu / (torch.bmm(K, v.unsqueeze(-1)).squeeze(-1) + 1e-8)
        
    T = u.unsqueeze(-1) * K * v.unsqueeze(1) # [B, N, M] 最优传输矩阵
    
    # 🌟 核心保护 3：算 Loss 时，把无穷大的 Cost 归零，防止 0 * inf 导致梯度爆炸(NaN)
    C_safe = C.masked_fill(~mask, 0.0)
    ot_loss = torch.sum(T * C_safe, dim=(1, 2)).mean()
    
    return ot_loss

class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-8):
        super(AsymmetricLoss, self).__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, x, y):
        # x: 模型的原始输出 (logits)
        # y: 19维真实标签 (mesh_label)
        
        # 1. 计算概率
        x_sigmoid = torch.sigmoid(x)
        xs_pos = x_sigmoid
        xs_neg = 1 - x_sigmoid

        # 2. 负样本硬截断 (过滤掉大量简单正常的样本，保护特征不被淹没)
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        # 3. 基础交叉熵
        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1 - y) * torch.log(xs_neg.clamp(min=self.eps))

        # 4. 🚀 核心：非对称聚焦 (Asymmetric Focusing)
        # 漏诊的惩罚 (温和)
        loss_pos = los_pos * (1 - xs_pos) ** self.gamma_pos
        # 幻觉的惩罚 (极重！)
        loss_neg = los_neg * (1 - xs_neg) ** self.gamma_neg

        return - (loss_pos + loss_neg).mean()
    
class BaseTrainer(object):
    def __init__(self, model, criterion, metric_ftns, optimizer, args):
        self.args = args

        self.device, device_ids = self._prepare_device(args.n_gpu)
        self.device = 0
        self.model = model.to(self.device)
        self.criterion = criterion

        # 🚀使用 ASL，并且不用传入任何人工统计的 pos_weight 数组！
        self.criterionBCE = AsymmetricLoss(gamma_neg=2.0, gamma_pos=1.0, clip=0.05).to(self.device)

        self.metric_ftns = metric_ftns
        self.optimizer = optimizer

        self.epochs = self.args.epochs
        self.save_period = self.args.save_period

        self.mnt_mode = args.monitor_mode
        self.mnt_metric = 'val_' + args.monitor_metric
        self.mnt_metric_test = 'test_' + args.monitor_metric
        assert self.mnt_mode in ['min', 'max']

        self.mnt_best = inf if self.mnt_mode == 'min' else -inf
        self.early_stop = getattr(self.args, 'early_stop', inf)

        self.start_epoch = 1
        self.checkpoint_dir = args.save_dir

        if not os.path.exists(self.checkpoint_dir):
            os.makedirs(self.checkpoint_dir)

        if args.resume is not None:
            self._resume_checkpoint(args.resume)

        self.best_recorder = {'val': {self.mnt_metric: self.mnt_best},
                              'test': {self.mnt_metric_test: self.mnt_best}}
        # self.sentence_bert = SentenceTransformer('distiluse-base-multilingual-cased')  # 会导致服务器上下载报错，改成下面的方式加载预训练模型
        sentence_bert_path = getattr(self.args, 'sentence_bert_path', '')  # 使用配置中的路径加载 Sentence-BERT 模型
        if sentence_bert_path and os.path.isdir(sentence_bert_path):
            self.sentence_bert = SentenceTransformer(sentence_bert_path)
        else:
            self.sentence_bert = SentenceTransformer('sentence-transformers/distiluse-base-multilingual-cased')
# 🚀 修复：必须把冻结的 SentenceBERT 也放到 GPU 上，否则前向传播必崩溃
        self.sentence_bert = self.sentence_bert.to(self.device)

# 🚀 彻底抛弃伪自动学习，采用完美对齐原论文物理意义的静态权重！
        # 0.6 给核心文本生成，0.4 给细粒度 OT 对齐，0.4 给 16 维实体门控分类
        self.lambada1 = 0.6
        self.lambada2 = 0.4
        self.lambada3 = 0.4

    @abstractmethod
    def _train_epoch(self, epoch):
        raise NotImplementedError

    def train(self):
        not_improved_count = 0
        df = None
        path = os.path.join(self.args.record_dir, 'log.csv')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        for epoch in range(self.start_epoch, self.epochs + 1):
            result = self._train_epoch(epoch)
            log = {'epoch': epoch}
            log.update(result)

            #修改变成生成文件不乱序
            if df is None:
                df = pd.DataFrame.from_dict(log, orient='index').T
            else:
                # 用 pd.DataFrame([log]) 替换 pd.Series(log)，保证行列对齐
                df = pd.concat([df, pd.DataFrame([log])], ignore_index=True)
            df.to_csv(path, index=False)
            self._record_best(log)

            for key, value in log.items():
                print('\t{:15s}: {}'.format(str(key), value))

            best = False
            if self.mnt_mode != 'off':
                try:
                    improved = (self.mnt_mode == 'min' and log[self.mnt_metric] <= self.mnt_best) or \
                               (self.mnt_mode == 'max' and log[self.mnt_metric] >= self.mnt_best)
                except KeyError:
                    print("Warning: Metric '{}' is not found. " "Model performance monitoring is disabled.".format(
                        self.mnt_metric))
                    self.mnt_mode = 'off'
                    improved = False

                if improved:
                    self.mnt_best = log[self.mnt_metric]
                    not_improved_count = 0
                    best = True
                else:
                    not_improved_count += 1

                if not_improved_count > self.early_stop:
                    print("Validation performance didn\'t improve for {} epochs. " "Training stops.".format(
                        self.early_stop))
                    break

            if epoch % self.save_period == 0:
                self._save_checkpoint(epoch, save_best=best)
        self._print_best()
        self._print_best_to_file()

    def _print_best_to_file(self):
        crt_time = time.asctime(time.localtime(time.time()))
        self.best_recorder['val']['time'] = crt_time
        self.best_recorder['test']['time'] = crt_time
        self.best_recorder['val']['seed'] = self.args.seed
        self.best_recorder['test']['seed'] = self.args.seed
        self.best_recorder['val']['best_model_from'] = 'val'
        self.best_recorder['test']['best_model_from'] = 'test'

        if not os.path.exists(self.args.record_dir):
            os.makedirs(self.args.record_dir)
        record_path = os.path.join(self.args.record_dir, self.args.dataset_name + '.csv')
        if not os.path.exists(record_path):
            record_table = pd.DataFrame()
        else:
            record_table = pd.read_csv(record_path)
        record_table = pd.concat([record_table, pd.DataFrame([self.best_recorder['val']])], ignore_index=True)
        record_table = pd.concat([record_table, pd.DataFrame([self.best_recorder['test']])], ignore_index=True)
        record_table.to_csv(record_path, index=False)

    def _prepare_device(self, n_gpu_use):
        n_gpu = torch.cuda.device_count()
        if n_gpu_use > 0 and n_gpu == 0:
            print("Warning: There\'s no GPU available on this machine," "training will be performed on CPU.")
            n_gpu_use = 0
        if n_gpu_use > n_gpu:
            print(
                "Warning: The number of GPU\'s configured to use is {}, but only {} are available " "on this machine.".
                format(n_gpu_use, n_gpu))
            n_gpu_use = n_gpu
        device = torch.device('cuda:0' if n_gpu_use > 0 else 'cpu')
        list_ids = list(range(n_gpu_use))
        return device, list_ids

    def _save_checkpoint(self, epoch, save_best=False):
        state = {
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'monitor_best': self.mnt_best
        }
        filename = os.path.join(self.checkpoint_dir, 'current_checkpoint.pth')
        torch.save(state, filename)
        print("Saving checkpoint: {} ...".format(filename))
        if save_best:
            best_path = os.path.join(self.checkpoint_dir, 'model_best.pth')
            torch.save(state, best_path)
            print("Saving current best: model_best.pth ...")

    def _resume_checkpoint(self, resume_path):
        resume_path = str(resume_path)
        print("Loading checkpoint: {} ...".format(resume_path))
        checkpoint = torch.load(resume_path)
        self.start_epoch = checkpoint['epoch'] + 1
        self.mnt_best = checkpoint['monitor_best']
        self.model.load_state_dict(checkpoint['state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])

        print("Checkpoint loaded. Resume training from epoch {}".format(self.start_epoch))

    def _record_best(self, log):
        improved_val = (self.mnt_mode == 'min' and log[self.mnt_metric] <= self.best_recorder['val'][
            self.mnt_metric]) or \
                       (self.mnt_mode == 'max' and log[self.mnt_metric] >= self.best_recorder['val'][self.mnt_metric])
        if improved_val:
            self.best_recorder['val'].update(log)

        improved_test = (self.mnt_mode == 'min' and log[self.mnt_metric_test] <= self.best_recorder['test'][
            self.mnt_metric_test]) or \
                        (self.mnt_mode == 'max' and log[self.mnt_metric_test] >= self.best_recorder['test'][
                            self.mnt_metric_test])
        if improved_test:
            self.best_recorder['test'].update(log)

    def _print_best(self):
        print('Best results (w.r.t {}) in validation set:'.format(self.args.monitor_metric))
        for key, value in self.best_recorder['val'].items():
            print('\t{:15s}: {}'.format(str(key), value))

        print('Best results (w.r.t {}) in test set:'.format(self.args.monitor_metric))
        for key, value in self.best_recorder['test'].items():
            print('\t{:15s}: {}'.format(str(key), value))


class Trainer(BaseTrainer):
    def __init__(self, model, criterion, metric_ftns, optimizer, args, lr_scheduler, train_dataloader, val_dataloader,
                 test_dataloader):
        super(Trainer, self).__init__(model, criterion, metric_ftns, optimizer, args)
        self.lr_scheduler = lr_scheduler
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader

    def logloss(self, y_true, y_pred, eps=1e-15):
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        assert (len(y_true) and len(y_true) == len(y_pred))

        p = np.clip(y_pred, eps, 1 - eps)
        loss = np.sum(- y_true * np.log(p) - (1 - y_true) * np.log(1 - p))

        return loss / len(y_true)

    def _train_epoch(self, epoch):
        train_loss = 0
        self.model.train()
        for batch_idx, (images_id, images, cap_lens, reports_ids, reports_masks, mesh_label) in tqdm(enumerate \
                    (self.train_dataloader), total=len(self.train_dataloader)):
            # 🚀 补上了 mesh_label.to(self.device)！让它去显卡！
            images, reports_ids, reports_masks, mesh_label = images.to(self.device), reports_ids.to(self.device), reports_masks.to(self.device), mesh_label.to(self.device)

            # =====================================================================
            # 🚀 核心改造区：带 Mask 的精细微观 OT 对齐
            # =====================================================================

            # 1. 前向传播：获取 98 个微观图块特征，以及 19维多标签预测结果
            output, patch_vision_feats, kmve_output = self.model(images, reports_ids, mode='train')

            # 2. 解码真实报告文本
            ground_truths = self.model.tokenizer.decode_batch(reports_ids[:, 1:].cpu().numpy())
            
            # 3. 获取 SentenceBERT 的词特征与 Mask
            features = self.sentence_bert.tokenizer(ground_truths, padding=True, truncation=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                word_embeddings = self.sentence_bert.forward(features)['token_embeddings']
            word_mask = features['attention_mask']

            # =====================================================================
            # 🏆 完全体 Loss 阵列：三大护法全开！
            # =====================================================================
            
            # 护法 1：OT 细粒度对齐 Loss (防止图文不符)
            OT_loss = compute_sinkhorn_loss(patch_vision_feats, word_embeddings, word_mask)

            # 护法 2：标准文本生成 Loss (交叉熵，保证句子通顺)
            RG_L = self.criterion(output, reports_ids, reports_masks)
            
            # 护法 3 (致命修复！)：19 维实体分类 BCE Loss
            # 有了它，19维分类器才懂认病理，后面的实体门控 Memory 才能被正确触发！ 这个要改
            KMVE_l = self.criterionBCE(kmve_output, mesh_label.float())
            
            # 总 Loss 融合 (完美结合生成、对齐与分类)
            total_loss = self.lambada1 * RG_L + self.lambada2 * OT_loss + self.lambada3 * KMVE_l
            
            train_loss = train_loss + (self.lambada1 * RG_L.item()) + \
                         (self.lambada2 * OT_loss.item()) + (self.lambada3 * KMVE_l.item())

            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_value_(self.model.parameters(), 0.1)
            self.optimizer.step()
            
        log = {'train_loss': train_loss / len(self.train_dataloader)}
        print("Train Loss:", log['train_loss'])

        # =====================================================================
        # 🛡️ 验证与测试区：完全保留原始结构，只修改接收参数，绝不删减任何功能
        # =====================================================================
        self.model.eval()
        with torch.no_grad():
            val_gts, val_res = [], []
            for batch_idx, (images_id, images, cap_lens, reports_ids, reports_masks, mesh_label) in tqdm(enumerate(
                    self.val_dataloader), total=len(self.val_dataloader)):
                images, reports_ids, reports_masks = images.to(self.device), reports_ids.to(self.device), reports_masks.to(self.device)
                
                output, _, _ = self.model(images, mode='sample')

                reports = self.model.tokenizer.decode_batch(output.cpu().numpy())
                ground_truths = self.model.tokenizer.decode_batch(reports_ids[:, 1:].cpu().numpy())
                val_res.extend(reports)
                val_gts.extend(ground_truths)
            val_met = self.metric_ftns({i: [gt] for i, gt in enumerate(val_gts)},
                                       {i: [re] for i, re in enumerate(val_res)})

            log.update(**{'val_' + k: v for k, v in val_met.items()})

        df = pd.DataFrame(columns=('key', 'gt', 'pred'))
        self.model.eval()
        with torch.no_grad():
            test_gts, test_res = [], []
            for batch_idx, (images_id, images, cap_lens, reports_ids, reports_masks, mesh_label) in tqdm(enumerate(
                    self.test_dataloader), total=len(self.test_dataloader)):
                images, reports_ids, reports_masks = images.to(self.device), reports_ids.to(self.device), reports_masks.to(self.device)
                
                output, _, _ = self.model(images, mode='sample')

                reports = self.model.tokenizer.decode_batch(output.cpu().numpy())
                ground_truths = self.model.tokenizer.decode_batch(reports_ids[:, 1:].cpu().numpy())
                
                batch_data = []
                for i_id, gt, pr in zip(images_id, ground_truths, reports):
                    batch_data.append({'key': i_id, 'gt': gt, 'pred': pr})
                df = pd.concat([df, pd.DataFrame(batch_data)], ignore_index=True)
                
                test_res.extend(reports)
                test_gts.extend(ground_truths)
                
            test_met = self.metric_ftns({i: [gt] for i, gt in enumerate(test_gts)},
                                        {i: [re] for i, re in enumerate(test_res)})

            filen_name = os.path.join(self.args.record_dir, 'test_result_{}.csv'.format(epoch))
            df.to_csv(filen_name, index=False, encoding='utf-8-sig')
            
            log.update(**{'test_' + k: v for k, v in test_met.items()})

        self.lr_scheduler.step()

        return log