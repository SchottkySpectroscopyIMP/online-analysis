import multiprocessing
from data_looper import FileProcessor

# ==============================================================================
# 配置参数（按需直接修改此处变量）
# ==============================================================================

# 1. 路径与文件前缀
# SOURCE_DIR = '/mnt/nas82_2/raw_data/puyuan82_data/Data/8243_TestModePY82_26-04-07_22-12-25'
# OUTPUT_DIR = '/mnt/nas_DAQRoom/analyzed_data/puyuan82_data/test_looper/8243_TestModePY82_26-04-07_22-12-25/file_cutInjection2'
SOURCE_DIR = 'C:/Users/van4w/Desktop/gtr-test/8226_TestModePY84_26-03-27_11-27-43/'
OUTPUT_DIR = 'C:/Users/van4w/Desktop/gtr-test/8226_TestModePY84_26-03-27_11-27-43/test_npz/'
FILE_PREFIX = 'PY84ch1'

# 2. 采集区间与衔接控制
# - 在线全量监听模式：START_INDEX = None, END_INDEX = None（自动从输出目录最大索引 + 1 续跑）
# - 指定区间模式（例如只采 2109 ~ 2111 三个文件）：START_INDEX = 2109, END_INDEX = 2111
START_INDEX = 2109              # 起始文件编号，None 表示自动续跑
END_INDEX = 2111                # 结束文件编号（含该文件），None 表示不停止持续监听
RESUME_FROM_PREV = True         # 指定 START_INDEX 时：True=若输出目录有前序(如2108)的 incomplete 则衔接，没有则从首触发开始；
                                #                     False=强制忽略历史 incomplete，独立从 START_INDEX 首触发开始

# 3. 在线防卡死与并发控制
EXPECTED_SIZE = 1024 * 1024 * 1024  # 原始 .data 预期大小 (Bytes)；设为 0 表示仅按大小稳定判断
CHECK_INTERVAL = 0.5                # 等待下一文件时的轮询间隔 (sec)
STABLE_TIME = 2.5                   # 在线模式下，文件大小连续不变的稳定窗口 (sec)
MAX_WORKERS = 6                     # 进程池核数上限（在线双 NAS 建议 4~8，设为 None 自动上限 8 核）
WAIT_LOG_INTERVAL = 15.0            # 等待文件未就绪时，终端打印状态心跳的间隔 (sec)

# 4. 频谱计算参数
WIN_LEN = 262144                # 频谱窗口长度
N_AVER = 2                      # 单帧平均次数
OVERLAPR = 0.60881              # 数据重叠率
N_HOP = 250108                  # 单帧数据间隔
# TODO = ['data_spectrogram', 'data_spectrum', 'png_spectrogram', 'png_spectrum']
TODO = ['data_spectrogram']

# ==============================================================================
# 运行程序
# ==============================================================================
if __name__ == '__main__':
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    multiprocessing.freeze_support()

    processor = FileProcessor(
        SOURCE_DIR=SOURCE_DIR,
        OUTPUT_DIR=OUTPUT_DIR,
        FILE_PREFIX=FILE_PREFIX,
        EXPECTED_SIZE=EXPECTED_SIZE,
        CHECK_INTERVAL=CHECK_INTERVAL,
        START_INDEX=START_INDEX,
        END_INDEX=END_INDEX,
        RESUME_FROM_PREV=RESUME_FROM_PREV,
        MAX_WORKERS=MAX_WORKERS,
        STABLE_TIME=STABLE_TIME,
        WAIT_LOG_INTERVAL=WAIT_LOG_INTERVAL,
    )
    processor.run(WIN_LEN, N_AVER, OVERLAPR, N_HOP, TODO)
