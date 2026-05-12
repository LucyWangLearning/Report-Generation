__author__ = 'Rio'
from pathlib import Path
from yacs.config import CfgNode as CN
config = CN()

ROOT_DIR = Path(__file__).resolve().parent.parent  # 根目录/KMVE_RG/config.py 适配Linux和Windows路径
RESULT_DIR = ROOT_DIR / 'Result'
DATA_DIR = ROOT_DIR / 'USData'

config.models = str(RESULT_DIR / 'Models' / 'model_best.pth') # 预训练模型保存路径
config.sentence_bert_path = str(ROOT_DIR / 'pretrained_models' / 'distiluse-base-multilingual-cased')  # 用于应对服务器上不能链接huggingface导致的下载报错，解决方法是把模型保存项目里，路径指向即可


#参数统一性
config.dataset_name = 'Mamary'
# config.distiller_num = 18 这个已没用
# liver:18; Mamary:18; Thyroid:5

#配置的数据集相关参数
config.image_dir = str(DATA_DIR / 'Mammary_report') # 超声图像数据目录
config.ann_path = str(DATA_DIR / 'new_Mammary2_with_labels2.json') # 注释数据JSON文件路径

#配置的技术关键词文件路径
config.jieba_dir = str(DATA_DIR / 'key_technical_words.txt')  # 技术关键词文件路径
config.technical_word = str(DATA_DIR / 'key_technical_words.txt')  # 技术关键词文件路径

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
config.save_dir = str(RESULT_DIR / 'Models')  # 模型保存目录
config.record_dir = str(RESULT_DIR / 'Records')  # 训练记录保存目录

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
config.attn_pth = str(RESULT_DIR / 'Attn_pth') # 注意力机制相关文件保存路径


