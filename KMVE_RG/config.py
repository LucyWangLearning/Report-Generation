__author__ = 'Rio'
from yacs.config import CfgNode as CN
config = CN()
config.models = r'D:\a_repo_pile\Ultrasound-Report-Generation-main\Result\Models\model_best.pth' # 预训练模型保存路径已修改好的参数 为自己的相关文件夹及地址


#参数统一性
config.dataset_name = 'Mamary'
# config.distiller_num = 18 这个已没用
# liver:18; Mamary:18; Thyroid:5


# 这边调整更改后 要记得保存后运行有效
# 注意自己的路径配置/U 有这个容易被解读错误  在 Python 字符串中，\U 是 Unicode 转义序列的开始标志，后面应该跟着8位十六进制数字表示一个 Unicode 字符。但在你的路径字符串
# \U 后面跟着的是 S，不是有效的8位十六进制数字
#解决方案：使用原始字符串 加个r

#配置的数据集相关参数
config.image_dir = r'D:\a_repo_pile\Ultrasound-Report-Generation-main\USData\Mammary_report' # 超声图像数据目录 已修改好的参数 为自己的相关文件夹及地址
config.ann_path = r'D:\a_repo_pile\Ultrasound-Report-Generation-main\USData\new_Mammary2_with_labels2.json' # 注释数据JSON文件路径 已修改好的参数 为自己的相关文件夹及地址

#配置的技术关键词文件路径
config.jieba_dir = r'D:\a_repo_pile\Ultrasound-Report-Generation-main\USData\key_technical_words.txt'  # 已修改好的参数 为自己的相关文件夹及地址
config.technical_word = r'D:\a_repo_pile\Ultrasound-Report-Generation-main\USData\key_technical_words.txt'  # 已修改好的参数 为自己的相关文件夹及地址

config.dict_pth = ' '

config.max_seq_length_train = 150
config.max_seq_length = 150
config.threshold = 3
config.num_workers = 0
config.batch_size = 32 
config.evaluate_batch = 1

config.visual_extractor = 'resnet101'
config.visual_extractor_pretrained = True

config.d_model = 512
config.d_ff = 512
config.d_vf = 2048
config.num_heads = 8
config.num_layers = 3
config.dropout = 0.1
config.logit_layers = 1
config.bos_idx = 0
config.eos_idx = 0
config.pad_idx = 0
config.use_bn = 0
config.drop_prob_lm = 0.5

config.sample_n = 1
config.output_logsoftmax = 1
config.decoding_constraintt = 0
#config.length_penalty = 'wu_0.8'

config.n_gpu = 1
config.epochs = 50

# 配置的模型保存路径
config.save_dir = r'D:\a_repo_pile\Ultrasound-Report-Generation-main\Result\Models'  # 模型保存目录 已修改好的参数 为自己的相关文件夹及地址
config.record_dir = r'D:\a_repo_pile\Ultrasound-Report-Generation-main\Result\Records'  # 训练记录保存目录 已修改好的参数 为自己的相关文件夹及地址

config.save_period = 1
config.monitor_mode = 'max'
config.monitor_metric = 'BLEU_4'
config.early_stop = 100
config.image_type = '2d'

config.optim = 'Adam'
config.lr_ve = 5e-5
config.lr_ed = 1e-3
config.weight_decay = 5e-5
config.amsgrad = True

config.lr_scheduler = 'StepLR'
config.step_size = 28
config.gamma = 0.1

config.seed = 42
config.resume = None

config.embedding_vector = 300
config.nhidden = 512
config.nlayers = 1
config.bidirectional = True
config.rnn_type = 'LSTM'

# text_image_losses.py
config.cuda = True
config.train_smooth_gamma3 = 10.0
config.train_smooth_gamma2 = 5.0
config.train_smooth_gamma1 = 4.0
config.attn_pth = r'D:\a_repo_pile\Ultrasound-Report-Generation-main\Result\Attn_pth' # 注意力机制相关文件保存路径


