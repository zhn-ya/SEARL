import numpy as np

def moving_average(a, window_size):
    """计算移动平均值，用于平滑奖励曲线。"""
    cumulative_sum = np.cumsum(np.insert(a, 0, 0))
    middle = (cumulative_sum[window_size:] - cumulative_sum[:-window_size]) / window_size
    r = np.arange(1, window_size, 2)
    begin = np.cumsum(a[:window_size - 1])[::2] / r
    end = (np.cumsum(a[:-window_size:-1])[::2] / r)[::-1]
    return np.concatenate((begin, middle, end))

def get_name_from_hp(**kwargs):
    """根据超参数字典生成一个字符串，用于命名文件夹。"""
    parts = []
    for key, value in sorted(kwargs.items()):
        if isinstance(value, bool):
            if value:
                parts.append(key)
        else:
            parts.append(f"{key}{value}")
    return "_".join(parts)