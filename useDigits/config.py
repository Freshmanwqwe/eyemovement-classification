import torch

class Config:
    EXPERIMENTS = ['AntiSaccade', 'Explore', 'LateralFixation', 'ProSaccade', 'Smooth-Horizontal', 'Smooth-Vertical']
    DATA_SIZE = [12, 3, 6, 6, 8, 9]
    # LABEL_NAME = 'MMSE'
    LABEL_NAME = 'MOCA'
    DATA_PATH = "data/data_MOCA_extend.json"
    # 训练集、验证集、测试集比例
    RATIO = {
        'train': 0.7,
        'val': 0.3,
    }
    
    EXP_INDEX = 5
    
    DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    BATCH_SIZE = 32
    NUM_WORKERS = 0
    # 学习率
    LR = 1e-6
    # epoch
    EPOCHS = 1000
    # 余弦退火调度器
    MAX_T = 1000
    MIN_LR = 1e-8
    # 定期保存
    SAVE_EPOCHS = 10
    OUTPUT_PATH = r"output"
    