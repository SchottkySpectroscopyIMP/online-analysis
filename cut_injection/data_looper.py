#
# Multiprocessing looper for .data
# cutting injection
#
# (2026) NanaVan@github
# Inspired by loopr.py by (2025) xaratustrah@github
#

import os
import sys
import re
import gc
import time
import signal
import multiprocessing
import concurrent.futures


def handle_windows(window_length, window=None, beta=None):
    '''
    handling various windows

    window_length:      length of the tapering window
    window:         to be chosen from ["bartlett", "blackman", "hamming", "hanning", "kaiser"]
                        if None, a rectangular window is implied
                        if "kaiser" is given, an additional argument of beta is expected
    '''
    import numpy as np
    if window is None:
        window_sequence = np.ones(window_length)
    elif window == "kaiser":
        if beta is None:
            raise ValueError("additional argument beta is empty!")
        else:
            window_sequence = np.kaiser(window_length, beta)
    else:
        window_func = getattr(np, window)
        window_sequence = window_func(window_length)
    return window_sequence


def _savez_atomic(final_path, **kwargs):
    """原子写 .npz：先写同目录临时文件再 os.replace，避免下游读到未写完的半成品"""
    import numpy as np
    dir_name = os.path.dirname(os.path.abspath(final_path))
    base_name = os.path.basename(final_path)
    tmp_path = os.path.join(dir_name, f".tmp_{os.getpid()}_{base_name}")
    try:
        np.savez(tmp_path, **kwargs)
        os.replace(tmp_path, final_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _async_processing_task(x_stack, info):
    """
    子进程任务：负责严格的 pyfftw 计算、归一化、绘图和原子存盘
    x_stack: 单次注入拼接好的完整一维信号
    """
    import numpy as np
    import pyfftw
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.colors as colors
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = None
    try:
        todo = info['todo']
        output_dir = info['output_dir']
        base_name = info['base_name']
        W = info['window_length']
        D = info['D']
        n_average = info['n_average']
        n_hop = info['n_hop']
        sampling_rate = info['sampling_rate']
        window_sequence = info['window_sequence']
        win_sq_sum = info['win_sq_sum']

        # 1. 严格复现原有的 stride + window 逻辑
        x_inj = x_stack
        min_len = W + D * (n_average - 1)
        if len(x_inj) >= min_len:
            n_frames = (len(x_inj) - min_len) // n_hop + 1
            shape = (n_frames, n_average, W)
            strides = (x_inj.strides[0] * n_hop, x_inj.strides[0] * D, x_inj.strides[0])
            grid_signal = np.lib.stride_tricks.as_strided(x_inj, shape=shape, strides=strides)

            # 2. 严格使用 pyfftw 计算
            fft_input = pyfftw.empty_aligned(shape, dtype='complex64')
            fft_input[:] = grid_signal * window_sequence
            fft_obj = pyfftw.builders.fftn(fft_input, axes=(-1,), threads=1)
            fft_res = fft_obj()

            # 3. 能量归一化与平均
            psd_all = np.absolute(np.fft.fftshift(fft_res, axes=-1))**2 / win_sq_sum / sampling_rate
            psd_array = np.mean(psd_all, axis=1)  # (n_frames, W)
        else:
            n_frames = 0
            psd_array = np.empty((0, W), dtype=np.float64)

        if info['additional_psd'] is not None:
            try:
                add_psd = info['additional_psd']
                if add_psd.ndim == 1:
                    add_psd = add_psd[np.newaxis, :]
                if n_frames > 0:
                    psd_array = np.vstack((add_psd, psd_array))
                else:
                    psd_array = add_psd
                n_frames += add_psd.shape[0]
            except Exception as ve:
                return f"FAILED: {base_name} during vstack. Error: {ve}"

        if n_frames == 0:
            return f"SKIPPED: {base_name} (数据长度不足一帧)"

        # 4. 频率裁剪与坐标生成
        frequencies = np.linspace(-sampling_rate / 2, sampling_rate / 2, W + 1)
        if W % 2 == 1:
            frequencies += sampling_rate / (2 * W)
        freq_idx_0, freq_idx_1 = np.searchsorted(frequencies, [-info['span'] / 2, info['span'] / 2])

        x_freq = frequencies[freq_idx_0:freq_idx_1 + 1] + info['center_frequency']
        y_time = np.arange(n_frames + 1) / sampling_rate * n_hop
        z_psd = psd_array[:, freq_idx_0:freq_idx_1]

        # 5. I/O 原子保存与绘图
        if 'data_spectrum' in todo:
            _savez_atomic(
                os.path.join(output_dir, f"{base_name}_spectrum.npz"),
                frequencies=x_freq[:-1],
                psd=np.mean(z_psd, axis=0)
            )

        if 'data_spectrogram' in todo:
            _savez_atomic(
                os.path.join(output_dir, f"{base_name}_spectrogram.npz"),
                frequencies=x_freq,
                times=y_time,
                psd_arrays=z_psd
            )

        if 'png_spectrum' in todo:
            fig = Figure(figsize=(10, 6))
            canvas = FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            ax.plot(x_freq[:-1] * 1e-3, np.mean(z_psd, axis=0))
            ax.set_yscale('log')
            ax.set_title(f'Average Spectrum\n{base_name}')
            ax.set_xlabel('Frequency [kHz]')
            ax.set_ylabel('Power Spectral Density [arb. unit]')
            ax.grid(True, which='both', ls='--', alpha=0.5)
            canvas.print_figure(os.path.join(output_dir, f"{base_name}_spectrum.png"), dpi=200)
            fig.clf()

        if 'png_spectrogram' in todo:
            fig = Figure(figsize=(12, 10))
            canvas = FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            norm = colors.LogNorm(vmin=max(z_psd.min(), 1e-18), vmax=z_psd.max())
            pcm = ax.pcolormesh(x_freq * 1e-3, y_time * 1e3, z_psd, shading='flat', cmap='viridis', norm=norm)
            ax.set_xlabel('Frequency [kHz]')
            ax.set_ylabel('Time [ms]')
            ax.set_title(f'Waterfall Plot\n{base_name}')
            fig.colorbar(pcm, ax=ax).set_label('Power Spectral Density [arb. unit]')
            canvas.print_figure(os.path.join(output_dir, f"{base_name}_spectrogram.png"), dpi=200)
            fig.clf()

        return f"SUCCESS: {base_name}"
    except Exception as e:
        return f"FAILED: {base_name} with error {e}"
    finally:
        if fig is not None:
            fig.clf()
        plt.close('all')
        gc.collect()


class FileProcessor:
    def __init__(
        self,
        SOURCE_DIR,
        OUTPUT_DIR,
        FILE_PREFIX,
        EXPECTED_SIZE,
        CHECK_INTERVAL,
        START_INDEX=None,
        END_INDEX=None,
        RESUME_FROM_PREV=True,
        MAX_WORKERS=None,
        STABLE_TIME=2.5,
        WAIT_LOG_INTERVAL=15.0,
    ):
        self.SOURCE_DIR = SOURCE_DIR
        self.OUTPUT_DIR = OUTPUT_DIR
        self.FILE_PREFIX = FILE_PREFIX
        self.EXPECTED_SIZE = EXPECTED_SIZE
        self.CHECK_INTERVAL = CHECK_INTERVAL
        self.START_INDEX = START_INDEX
        self.END_INDEX = END_INDEX
        self.RESUME_FROM_PREV = RESUME_FROM_PREV
        self.MAX_WORKERS = MAX_WORKERS
        self.STABLE_TIME = STABLE_TIME
        self.WAIT_LOG_INTERVAL = WAIT_LOG_INTERVAL

        if self.START_INDEX is not None and self.END_INDEX is not None:
            if self.START_INDEX > self.END_INDEX:
                raise ValueError(f"START_INDEX ({self.START_INDEX}) 不能大于 END_INDEX ({self.END_INDEX})")

        self.running = True
        self.futures = []
        self._wait_state = {
            'path': None,
            'last_size': -1,
            'stable_since': None,
            'last_log_time': 0.0,
        }

        if not os.path.exists(self.OUTPUT_DIR):
            os.makedirs(self.OUTPUT_DIR, exist_ok=True)

        self.current_index = self._get_start_index()
        self._init_executor()

        # 注册信号捕获，处理 Ctrl+C
        signal.signal(signal.SIGINT, self._handle_exit)
        if hasattr(signal, 'SIGTERM'):
            signal.signal(signal.SIGTERM, self._handle_exit)

    def _init_executor(self):
        '''初始化或重建进程池'''
        if self.MAX_WORKERS is not None and self.MAX_WORKERS > 0:
            workers = int(self.MAX_WORKERS)
        else:
            # 默认上限 8 核，避免在多核服务器上拉满核心并打爆 NAS I/O
            workers = min(8, max(1, multiprocessing.cpu_count() - 1))
        print(f'[*] 正在启动/重建进程池 (workers: {workers})')
        self.executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            initializer=self._worker_ini_fn
        )

    def _get_start_index(self):
        '''确定起始索引：优先使用手动指定的 START_INDEX，否则从输出目录续跑'''
        if self.START_INDEX is not None:
            print(f"[*] 已手动指定起始文件索引：{self.START_INDEX}" +
                  (f" -> 结束索引：{self.END_INDEX}" if self.END_INDEX is not None else "（在线持续监听）"))
            return int(self.START_INDEX)

        existing_files = os.listdir(self.OUTPUT_DIR)
        indices = []
        esc_prefix = re.escape(self.FILE_PREFIX)
        pattern = re.compile(rf"_{esc_prefix}_(\d+)(?:-(\d+))?_")
        for f in existing_files:
            if not f.endswith('.npz') or f.startswith('.tmp_'):
                continue
            m = pattern.search(f)
            if m:
                end_idx = int(m.group(2)) if m.group(2) is not None else int(m.group(1))
                indices.append(end_idx)
        if not indices:
            return 0

        last_index = max(indices)
        print(f"[*] 检测到已处理至索引：{last_index}，将从 {last_index + 1} 开始。")
        return last_index + 1

    def _find_last_file(self, index):
        '''检索前一个索引 (index - 1) 生成的 incomplete 文件'''
        prev_index = index - 1
        if prev_index < 0:
            return None
        esc_prefix = re.escape(self.FILE_PREFIX)
        pattern = re.compile(rf"_{esc_prefix}_(\d+)(?:-(\d+))?_.*incomplete.*\.npz$")
        target_files = []
        for filename in os.listdir(self.OUTPUT_DIR):
            if filename.startswith('.tmp_'):
                continue
            m = pattern.search(filename)
            if m:
                end_idx = int(m.group(2)) if m.group(2) is not None else int(m.group(1))
                if end_idx == prev_index:
                    target_files.append(filename)
        if target_files:
            target_files.sort()
            return os.path.basename(target_files[-1])
        return None

    def _delete_assigned_incomplete_file(self, last_file):
        '''
        删除已被当前文件合并覆盖的前序 incomplete 文件：
        1. 含有 trigger_i_incomplete 且 i > 0
        2. 跨文件未闭合中间文件 trigger_incomplete（不含数字）
        '''
        should_delete = False
        _match = re.search(r'trigger_(\d+)_incomplete', last_file)
        if _match:
            if int(_match.group(1)) > 0:
                should_delete = True
        elif 'trigger_incomplete' in last_file:
            should_delete = True

        if should_delete:
            file_path = os.path.join(self.OUTPUT_DIR, last_file)
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                    print(f'[!] 删除掉前序不完整文件：{last_file}')
                except OSError as e:
                    print(f'[!] 删除前序不完整文件失败 ({last_file}): {e}')

    @staticmethod
    def _worker_ini_fn():
        # 子进程忽略 Ctrl+C，并限制 BLAS/OMP 线程数防抢核
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"

    def _handle_exit(self, signum, frame):
        '''捕获到 Ctrl+C / SIGTERM 时的响应：只改变状态，等待当前文件处理完安全退出'''
        if self.running:
            print("\n[!] 接收到退出信号。正在处理当前文件，请稍候...")
            self.running = False

    def _reset_wait_state(self):
        self._wait_state = {
            'path': None,
            'last_size': -1,
            'stable_since': None,
            'last_log_time': 0.0,
        }

    def is_file_ready(self, path, current_index):
        '''
        纯只读、防 NAS 锁死、免疫时钟偏差的文件就绪校验。
        返回: (is_ready: bool, status_reason: str)
        '''
        now = time.monotonic()

        try:
            st = os.stat(path)
        except OSError:
            return False, "文件尚未生成"

        cur_size = st.st_size
        if cur_size < 256:
            return False, f"文件过小 ({cur_size} Bytes)"

        # 检测下一个编号文件是否已存在（若存在说明 DAQ 已切到下一文件，当前文件已写完）
        next_file = os.path.join(self.SOURCE_DIR, f'{self.FILE_PREFIX}_{current_index + 1}.data')
        next_exists = os.path.exists(next_file)

        # 大小未达到预期且下一文件尚未出现 -> 仍在持续写入中
        if self.EXPECTED_SIZE and self.EXPECTED_SIZE > 0 and cur_size < self.EXPECTED_SIZE:
            if not next_exists:
                self._wait_state['path'] = path
                self._wait_state['last_size'] = cur_size
                self._wait_state['stable_since'] = now
                return False, f"写入中 ({cur_size / 1024**2:.1f} / {self.EXPECTED_SIZE / 1024**2:.1f} MB)"

        # 基于本机单调时钟判断文件大小连续稳定，完全不依赖 NAS 与服务器时钟同步
        if self._wait_state['path'] != path or self._wait_state['last_size'] != cur_size:
            self._wait_state['path'] = path
            self._wait_state['last_size'] = cur_size
            self._wait_state['stable_since'] = now
            return False, f"文件大小更新为 {cur_size / 1024**2:.1f} MB，等待稳定..."

        elapsed = now - self._wait_state['stable_since']
        # 若下一文件已存在（离线或有积压），仅需短暂稳定确认即可快速放行
        required_stable = min(0.5, self.STABLE_TIME) if next_exists else self.STABLE_TIME
        if elapsed < required_stable:
            return False, f"等待写入稳定 ({elapsed:.1f} / {required_stable:.1f} s)"

        # 纯只读探测前 256 字节包头，绝不用 'a+b' 写模式触发 NAS 锁阻塞
        try:
            with open(path, 'rb') as f:
                header = f.read(256)
            if len(header) < 256:
                return False, "包头读取不完整"
        except OSError as e:
            return False, f"只读打开失败: {e}"

        return True, "READY"

    def run(self, WIN_LEN, N_AVER, OVERLAPR, N_HOP, TODO):
        '''主处理循环'''
        range_desc = f"{self.current_index} -> {self.END_INDEX}" if self.END_INDEX is not None else f"{self.current_index} -> 在线监听"
        print(f"[*] 程序启动，处理范围：{range_desc}")

        is_first_file_of_run = True

        try:
            while True:
                # 若设定了 END_INDEX 且已超过，安全结束
                if self.END_INDEX is not None and self.current_index > self.END_INDEX:
                    print(f"[√] 已完成指定区间（至索引 {self.END_INDEX}），程序正常结束。")
                    break

                target_file = os.path.join(self.SOURCE_DIR, f'{self.FILE_PREFIX}_{self.current_index}.data')

                # 1. 判断文件是否 ready
                ready, reason = self.is_file_ready(target_file, self.current_index)
                if ready:
                    self._reset_wait_state()

                    # 若是手动指定 START_INDEX 的首个文件且 RESUME_FROM_PREV=False，不衔接历史 incomplete
                    if is_first_file_of_run and self.START_INDEX is not None and not self.RESUME_FROM_PREV:
                        last_file = None
                        print(f"[*] 独立区间模式：跳过前序 incomplete 检索，直接从 {os.path.basename(target_file)} 起步。")
                    else:
                        last_file = self._find_last_file(self.current_index)

                    lastfile_path = os.path.join(self.OUTPUT_DIR, last_file) if last_file else None
                    time_0 = time.time()
                    print(f"\n[*] 开始处理文件：{os.path.basename(target_file)}")

                    try:
                        self.file_cutInjection(
                            target_file,
                            self.OUTPUT_DIR,
                            WIN_LEN,
                            N_AVER,
                            OVERLAPR,
                            self.executor,
                            todo=TODO,
                            n_hop=N_HOP,
                            window='kaiser',
                            beta=14,
                            last_file=lastfile_path
                        )

                        # 2. 分段等待异步任务完成（保持对信号与异常的响应）
                        pending = set(self.futures)
                        while pending:
                            done, pending = concurrent.futures.wait(pending, timeout=1.0)
                            for f in done:
                                try:
                                    res = f.result()
                                    if "FAILED" in res or "SKIPPED" in res:
                                        print(f"[!] 任务提示：{res}")
                                except Exception as e:
                                    print(f"[!] 任务执行崩溃：{e}")
                        self.futures = []

                    except concurrent.futures.process.BrokenProcessPool:
                        print("[!] 检测到进程池损坏，尝试重启进程池，并重试当前文件...")
                        self.executor.shutdown(wait=False)
                        self.futures = []
                        self._init_executor()
                        continue

                    print(f'[*] 处理该文件耗时 {time.time() - time_0:.3f} sec')
                    if last_file is not None:
                        self._delete_assigned_incomplete_file(last_file)

                    is_first_file_of_run = False
                    self.current_index += 1
                    gc.collect()

                    if not self.running:
                        print("[!] 检测到退出信号，当前文件已处理结束。安全退出。")
                        break
                else:
                    if not self.running:
                        break
                    # 定期打印等待心跳，杜绝“无声假死”
                    now = time.monotonic()
                    if now - self._wait_state['last_log_time'] >= self.WAIT_LOG_INTERVAL:
                        ts_str = time.strftime('%H:%M:%S')
                        print(f"[等待 {ts_str}] {os.path.basename(target_file)} 未就绪 -> {reason}")
                        self._wait_state['last_log_time'] = now
                    time.sleep(self.CHECK_INTERVAL)
        finally:
            print("[*] 正在关闭进程池 ...")
            self.executor.shutdown(wait=True)
            print('[√] 程序已安全退出。')

    def file_cutInjection(
        self,
        input_file,
        output_dir,
        window_length,
        n_average,
        overlap_ratio,
        executor,
        todo,
        n_hop=None,
        window=None,
        beta=None,
        last_file=None
    ):
        import numpy as np
        import pyfftw
        from preprocessing import Preprocessing

        # 参数初始化
        window_sequence = handle_windows(window_length, window, beta)
        win_sq_sum = np.sum(window_sequence**2)
        D = int((1 - overlap_ratio) * window_length)
        N = int(window_length + D * (n_average - 1))
        n_point = window_length
        if n_hop is None:
            n_hop = N

        base_fname = os.path.basename(input_file)
        _current_fileIndex = int(base_fname.split('_')[1].split('.')[0])
        parent_folder = os.path.basename(os.path.dirname(os.path.abspath(input_file)))
        _prefix = parent_folder.split('_')[0] + '_' + base_fname.split('_')[0]  # 例如 8249_PY82ch1

        bud = Preprocessing(input_file, puyuan_new=True, abs_trigger=False)
        ThisFileTimestamp = bud.date_time + np.timedelta64(8, 'h')  # convert to '+08' timezone

        # 处理前序文件的残余内容
        start_fileIndex_for_cross = _current_fileIndex - 1
        if last_file is None:
            additional_x, lastTriggerData_remain, trigger_frame, offset = np.array([]), 0, 0, 0
            psd_array = np.empty((0, n_point), dtype=np.float64)
            trigger_inLastFile = False
            ThisDataTimestamp = ThisFileTimestamp
        else:
            last_base = os.path.basename(last_file)
            trigger_inLastFile = False
            _match_trig = re.search(r'trigger_(\d+)_incomplete', last_base)
            if _match_trig:
                trigger_inLastFile = int(_match_trig.group(1)) > 0
            elif 'trigger_incomplete' in last_base:
                # 跨多文件无触发延续下来的 incomplete，前序必然存在触发
                trigger_inLastFile = True

            # 提取前序跨文件的起始序号（兼容跨 3 个以上文件，如 2109-2110 -> 2109-2111）
            esc_prefix = re.escape(self.FILE_PREFIX)
            _match_span = re.search(rf'_{esc_prefix}_(\d+)(?:-\d+)?_', last_base)
            if _match_span:
                start_fileIndex_for_cross = int(_match_span.group(1))

            with np.load(last_file) as _f:
                if trigger_inLastFile:
                    additional_x = _f['addition_data']
                    lastTriggerData_remain = len(additional_x)
                    psd_array = _f['psd_arrays']
                    trigger_frame, offset = len(_f['times']) - 1, 0
                    _match_ts = re.search(r'(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})', last_base)
                    if _match_ts:
                        ThisDataTimestamp = np.datetime64(
                            _match_ts.group(1)[:11] + _match_ts.group(1)[11:].replace('-', ':'), 's'
                        )
                    else:
                        ThisDataTimestamp = ThisFileTimestamp
                else:
                    additional_x = _f['addition_data']
                    lastTriggerData_remain = len(additional_x)
                    psd_array = np.empty((0, n_point), dtype=np.float64)
                    trigger_frame, offset = 0, 0
                    _match_ts = re.search(r'(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})', last_base)
                    if _match_ts:
                        ThisDataTimestamp = (
                            np.datetime64(_match_ts.group(1)[:11] + _match_ts.group(1)[11:].replace('-', ':'), 's')
                            + np.timedelta64(int(_f['times'][-1]), 's')
                        )
                    else:
                        ThisDataTimestamp = ThisFileTimestamp

        # 情况 A：整个文件内不存在触发信号
        if len(bud.trigger_timestamp) == 0:
            print('[!] 当前文件内无触发信号，将按普通频谱处理！')
            dummy = pyfftw.empty_aligned((n_average, window_length))
            fft = pyfftw.builders.fft(dummy, n=n_point, overwrite_input=True, threads=1)
            ThisTriggerData_remain = bud.n_sample
            while True:
                if ThisTriggerData_remain > N:
                    x = np.hstack((additional_x, bud.load(N - lastTriggerData_remain, offset)[1]))
                    _signal = np.lib.stride_tricks.as_strided(
                        x, (n_average, window_length), (x.strides[0] * D, x.strides[0])
                    ) * window_sequence
                    frame_psd = np.mean(
                        np.absolute(np.fft.fftshift(fft(_signal), axes=-1))**2 / win_sq_sum / bud.sampling_rate,
                        axis=0
                    )
                    if trigger_frame == 0:
                        psd_array = frame_psd
                    else:
                        psd_array = np.vstack((psd_array, frame_psd))
                    ThisTriggerData_remain -= n_hop
                    trigger_frame += 1
                    if lastTriggerData_remain > 0:
                        if lastTriggerData_remain - n_hop > 0:
                            offset = 0
                            additional_x = additional_x[n_hop:]
                            lastTriggerData_remain = len(additional_x)
                        else:
                            offset = n_hop - lastTriggerData_remain
                            additional_x = np.array([])
                            lastTriggerData_remain = 0
                    else:
                        offset += n_hop
                else:
                    additional_x = np.hstack((additional_x, bud.load(ThisTriggerData_remain, offset)[1]))
                    lastTriggerData_remain = len(additional_x)
                    offset = 0
                    frequencies = np.linspace(-bud.sampling_rate / 2, bud.sampling_rate / 2, n_point + 1)
                    if n_point % 2 == 1:
                        frequencies += bud.sampling_rate / (2 * n_point)
                    x_frequency = frequencies + bud.center_frequency
                    y_time = np.arange(trigger_frame + 1) / bud.sampling_rate * n_hop
                    z_psd_array = psd_array

                    time_str = ThisDataTimestamp.astype('datetime64[s]').item().strftime('%Y-%m-%dT%H-%M-%S')
                    if (not trigger_inLastFile) or (last_file is None):
                        out_name = f'{_prefix}_{_current_fileIndex:04d}_trigger_0_incomplete_{time_str}_spectrogram.npz'
                        print('[*] 当前无触发文件的前序文件也无触发或不存在，保留时频谱 ...')
                    else:
                        out_name = f'{_prefix}_{start_fileIndex_for_cross:04d}-{_current_fileIndex:04d}_trigger_incomplete_{time_str}_spectrogram.npz'
                        print('[*] 当前无触发文件将与前序文件剩余部分合并，保留时频谱 ...')
                    _savez_atomic(
                        os.path.join(output_dir, out_name),
                        frequencies=x_frequency,
                        times=y_time,
                        psd_arrays=z_psd_array,
                        addition_data=additional_x
                    )
                    print(f'[√] 文件生成：{out_name}')
                    break
            return

        # 情况 B：文件内存在触发信号
        for trigger_i, trigger_timestamp in enumerate(bud.trigger_timestamp):
            # 内存管理：定期清理已完成的任务
            if len(self.futures) > 8:
                done, not_done = concurrent.futures.wait(
                    self.futures, timeout=0.1,
                    return_when=concurrent.futures.FIRST_COMPLETED
                )
                for f in done:
                    try:
                        res = f.result()
                        if "FAILED" in res or "SKIPPED" in res:
                            print(f"[!] 任务提示：{res}")
                    except Exception as e:
                        print(f"[!] 任务执行崩溃：{e}")
                self.futures = list(not_done)

            ThisTriggerData_remain = trigger_timestamp * bud.data_len + lastTriggerData_remain - offset
            if trigger_i == 0 and trigger_frame == 0:
                print('[!] 当前含新注入的文件为起始文件，生成文件将从首次注入开始 ...')
                offset = trigger_timestamp * bud.data_len
                ThisDataTimestamp = ThisFileTimestamp + np.timedelta64(int(offset / bud.sampling_rate), 's')
                additional_x = np.array([])
                lastTriggerData_remain = 0
                continue

            if trigger_i == 0:
                time_str = ThisDataTimestamp.astype('datetime64[s]').item().strftime('%Y-%m-%dT%H-%M-%S')
                base_name = f'{_prefix}_{start_fileIndex_for_cross:04d}-{_current_fileIndex:04d}_trigger_{time_str}'
                additional_psd = psd_array.copy()
                print(f'[!] 当前文件将和前序文件残余部分拼接，生成文件 {base_name}')
            else:
                time_str = ThisDataTimestamp.astype('datetime64[s]').item().strftime('%Y-%m-%dT%H-%M-%S')
                base_name = f'{_prefix}_{_current_fileIndex:04d}_trigger_{trigger_i}_{time_str}'
                additional_psd, additional_x = None, np.array([])

            x_injection = np.hstack((additional_x, bud.load(trigger_timestamp * bud.data_len - offset, offset)[1]))

            info = {
                'window_length': window_length,
                'D': D,
                'n_average': n_average,
                'n_hop': n_hop,
                'sampling_rate': bud.sampling_rate,
                'window_sequence': window_sequence,
                'win_sq_sum': win_sq_sum,
                'span': bud.span,
                'center_frequency': bud.center_frequency,
                'todo': todo,
                'output_dir': output_dir,
                'base_name': base_name,
                'additional_psd': additional_psd,
            }
            try:
                future = executor.submit(_async_processing_task, x_injection.copy(), info)
                self.futures.append(future)
            except concurrent.futures.process.BrokenProcessPool:
                raise

            lastTriggerData_remain, trigger_frame = 0, 0
            offset = trigger_timestamp * bud.data_len
            ThisDataTimestamp = ThisFileTimestamp + np.timedelta64(int(offset / bud.sampling_rate), 's')

        # 处理本文件最后一个触发之后的剩余数据
        trigger_i += 1
        additional_x = np.array([])
        lastTriggerData_remain = 0
        trigger_frame = 0
        psd_array = np.empty((0, n_point), dtype=np.float64)
        ThisTriggerData_remain = bud.n_sample - offset

        dummy = pyfftw.empty_aligned((n_average, window_length))
        fft = pyfftw.builders.fft(dummy, n=window_length, overwrite_input=True, threads=1)
        print('[*] 正在处理本文件剩余数据...')
        while True:
            if ThisTriggerData_remain > N:
                x = np.hstack((additional_x, bud.load(N - lastTriggerData_remain, offset)[1]))
                _signal = np.lib.stride_tricks.as_strided(
                    x, (n_average, window_length), (x.strides[0] * D, x.strides[0])
                ) * window_sequence
                frame_psd = np.mean(
                    np.absolute(np.fft.fftshift(fft(_signal), axes=-1))**2 / win_sq_sum / bud.sampling_rate,
                    axis=0
                )
                if trigger_frame == 0:
                    psd_array = frame_psd
                else:
                    psd_array = np.vstack((psd_array, frame_psd))
                ThisTriggerData_remain -= n_hop
                trigger_frame += 1
                offset += n_hop
            else:
                additional_x = np.hstack((additional_x, bud.load(ThisTriggerData_remain, offset)[1]))
                lastTriggerData_remain = len(additional_x)
                offset = 0
                frequencies = np.linspace(-bud.sampling_rate / 2, bud.sampling_rate / 2, n_point + 1)
                if n_point % 2 == 1:
                    frequencies += bud.sampling_rate / (2 * n_point)
                x_frequency = frequencies + bud.center_frequency
                y_time = np.arange(trigger_frame + 1) / bud.sampling_rate * n_hop
                z_psd_array = psd_array

                time_str = ThisDataTimestamp.astype('datetime64[s]').item().strftime('%Y-%m-%dT%H-%M-%S')
                out_name = f'{_prefix}_{_current_fileIndex:04d}_trigger_{trigger_i}_incomplete_{time_str}_spectrogram.npz'
                _savez_atomic(
                    os.path.join(output_dir, out_name),
                    frequencies=x_frequency,
                    times=y_time,
                    psd_arrays=z_psd_array,
                    addition_data=additional_x
                )
                print(f'[√] 本文件剩余部分保存：{out_name}')
                break
