# GBMediaPlayer · 在初代 Game Boy 上播放有声视频

[English](README.md) · [开发日志](docs/development.zh-CN.md) · [播放器详解](docs/player.zh-CN.md) · [格式规范](docs/format.md) · [测试记录](docs/validation.md)

把视频和单声道音轨编成一张可以直接运行的 Game Boy 卡带。目标是让初代 Game Boy 也能完整播放[あにら 制作的 Bad Apple!! PV](https://www.nicovideo.jp/watch/sm8628149)，同时可以用相同的工具转换其他视频。

本次测试的 30 fps 片源共有 6,573 帧。画面等比缩放到 160 × 120，上下各留 12 像素黑边。初代机单倍速仿真逐帧通过。Game Boy Color 可以从同一张卡带读取增强音轨。实机烧录和模拟输出仍待验证。

## 编译与播放

安装 Python 3.10 或更高版本，以及 [RGBDS](https://rgbds.gbdev.io/)。确保终端能找到 `rgbasm`、`rgblink` 和 `rgbfix`。仓库不含媒体素材、编译产物和模拟器，请自行准备片源。

```sh
python -m pip install -r requirements.txt
python tools/build.py images/badapple.mp4 --strict --reserve-lines 20 --seek-seconds 10 -o bin/badapple.gb
```

把片源放在 `images/badapple.mp4` 后，Windows 直接运行 `.\.build.cmd`，Linux 或 macOS 运行 `sh .build.sh`。不带参数时等同于上面的编译命令。传入参数后走通用模式，仍可省略默认片源的路径，严格保真、预留时间和跳转选项需自行指定。

用 [SameBoy](https://sameboy.github.io/) 打开生成的 `.gb`。请保留同目录的 `.json` 和 `.sym` 以便验证。模拟器选 Game Boy 可以检查初代机播放，选 Game Boy Color 可以听增强音轨。实机需要支持对应 ROM 容量和完整 9 位 MBC5 换页的卡带。

GBMediaPlayer 源自 Dwscdv3 的[无声播放器 BadBoy](https://github.com/Dwscdv3/BadBoy)。为方便复现旧卡带和兼容已有脚本，ROM 内部标题沿用 `BADBOY`，Python 包名沿用 `badboy`。

## 可以铺满屏幕吗？

图块模式按显示宽高比把画面等比缩放到 **160 × 144** 以内，空余位置居中补黑。光栅模式的画布固定在 **160 × 120**，能独立存放 300 个图块。自动模式下，等比缩放后高度超过 120 像素的画面会继续使用图块模式。

| 片源宽高比 | 图块模式有效画面 | 光栅模式有效画面 |
| --- | --- | --- |
| 10∶9 | 160 × 144，全屏 | 133 × 120 |
| 4∶3 | 160 × 120 | 160 × 120 |
| 16∶9 | 160 × 90 | 160 × 90 |
| 9∶16 | 81 × 144 | 68 × 120 |

全屏有 360 个格子，多个格子可以引用同一图块。每帧实际可用的不同图块数仍受显存、上传时间和卡带容量限制。JSON 中的 `width` 和 `height` 表示补黑边前的有效尺寸。

对于方形像素的 480 × 360 片源，下例从左右各裁掉 40 像素，剩下的 400 × 360 恰好铺满屏幕。想保留完整构图时省略裁剪参数。

```sh
python tools/build.py movie.mp4 --mode tiles --crop 400:360:40:0 --fit -o bin/fullscreen.gb
```

## 播放控制

| 按键 | 操作 |
| --- | --- |
| Start | 暂停、继续，片尾重播 |
| Select | 从头播放 |
| A | 切换静音 |
| 播放中按左 / 右 | 上一段 / 下一段，需在编译时加 `--seek-seconds` |
| 启动时按住 B | 强制使用方波声道备用方案 |

## 调节画质与容量

`--strict` 要求缩放、取样、四灰阶转换后的目标图块全部保真。有任何一帧无法按时解码，编译就会报错。Game Boy 约每秒刷新 59.7275 次。在上述片源中，6,513 帧各显示两次刷新，60 帧各显示一次，完整片尾比原片早约 4.95 毫秒。

喜欢干净的剪影可以保留默认的就近取色。想看清月亮周围的微光和渐变转场，可以加上 `--gradients`。它在大面积渐变中加入位置固定的网点，并降低轮廓附近的网点强度。

```sh
python tools/build.py images/badapple.mp4 --strict --reserve-lines 20 --seek-seconds 10 --gradients -o bin/badapple-glow.gb
```

真人视频可以先试 `--photo --fit`。编码器会合并相似图块、复用上次显示后留在显存中的图块，并按不同镜头的需要调整预算。这个过程有损，改动像素数和实际容量写入同名 JSON 文件。

Windows 安装好上述依赖后，可以把一个视频拖到 [Convert-Video.cmd](Convert-Video.cmd)。它使用下面第一条命令的参数，在 `bin/converted` 中为每次转换创建单独的目录。同名目录会自动加序号。转换完成后将其中的 `.gb` 拖进模拟器即可。

```sh
python tools/build.py movie.mp4 --photo --fit --crop auto --seek-seconds 10 -o bin/movie.gb
python tools/build.py movie.mp4 --start 10 --duration 15 --mode raster --strict --photo -o bin/clip.gb
python tools/build.py --help
```

- 命令行默认保留整个画面并等比缩放。`--crop auto` 在选定区间内最多抽查 13 帧，只尝试裁去稳定且对称的黑边。为使每个像素对应相同大小的采样区域，左右可能各保留最多 3 个屏幕像素的额外黑边。实际矩形记录在 JSON 的 `crop` 中。片中有贴边字幕或画幅会改变时，建议省略此参数，或用 `--crop 宽:高:左:上` 在旋转和缩放前手工裁剪。
- `--mode tiles` 使用双缓冲和共享图块。加上 `--reserve-lines N` 后，每个解码窗口都会留出至少 N 条不执行视频指令的扫描线。
- `--mode raster` 适合较短的复杂视频，完整保留 160 × 120 的 300 个图块，帧率上限约 29.864 fps。自动模式也可能选用它。需要固定帧率时显式传入 `--fps`。
- 如果指定的帧率高于相应模式的上限，编译器会提示并按上限采样。图块模式最高约 59.7275 fps。可从 JSON 的 `requested_fps` 和 `fps` 查看请求值和实际值。
- `--cadence nearest` 默认选择离原片时间戳最近的一次刷新。可选的 `--cadence motion` 把长短不一的停留尽量安排在运动较小的位置，允许最多 0.6 次刷新的起始时间偏差。两种方案保留完全相同的采样帧数和总时长。
- `--seek-seconds N` 每隔 N 秒选取最接近的一帧作为跳转点，最多 64 个。最后一段按右键回到开头。跳转和重播均保留静音状态。不加此参数可以节省容量。
- `--merge-rms` 调节相近图块的合并容差，`--max-tiles` 限制每帧独占的图块数。遇到容量或时序硬限制，最终变化可能超过初始容差。
- 默认的 `--audio-mode auto` 会在容量允许时加入 CGB 增强音轨。`high` 要求带声音的片源必须保留这条音轨，`standard` 只保留基础音轨，`--no-audio` 把空间留给视频。
- `--audio-mode wide` 与 `high` 占用相同的容量，编码耗时更长。它可以在兼容的 GBC 上保留原曲中更多的高频，代价是初代和 GBA 的噪声可能增加。试听时请保持相同的机型和音量。
- `--legacy` 读取旧版 [GameBoyImageConverter](tools/GameBoyImageConverter/) 生成的 `resources.bin` 和 `resources.inc`，编译原版无声播放器。

## 验证

```sh
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python tools/verify.py bin/badapple.gb
python tools/verify.py bin/badapple.gb --cgb
python tools/measure_video.py images/badapple.mp4 bin/badapple.gb --csv bin/quality/badapple.csv -o bin/quality/badapple.json
```

用浏览器在本地打开[逐帧查看器](tools/inspect_frames.html)，拖入一份或两份 `--csv` 报告。可以查找最差帧、对比两版差距、放大时间轴，并用左右键逐帧查看。加上 `--vmaf 1` 可导出原尺寸的 VMAF 和 NEG 两条曲线，需要带 libvmaf 的 FFmpeg。

还可以用适合当前系统的 [SameBoy libretro 核心](https://docs.libretro.com/library/sameboy/) 交叉验证。加上 `--wav-dir` 会保存模拟器的声音输出。`--check-seeks` 模拟按左右键，适用于有跳转点的卡带。`--check-controls` 在有连续动作的片段暂停、继续。配合 `--wav-dir` 还能检查静音效果，并将各次操作后恢复的声音与连续播放到同一位置的声音进行比对。

```sh
python tools/verify_sameboy.py bin/badapple.gb --core sameboy_libretro.dll --model dmg cgb agb --wav-dir bin/sound --check-seeks --check-controls
python tools/measure_audio.py images/badapple.mp4 bin/sound/badapple-dmg.wav bin/sound/badapple-cgb.wav
```

默认使用核心内置的启动程序。`--system-dir bin/SameBoy` 可指定 SameBoy 的启动文件目录。还可以用 `--model dmg pocket cgb0 cgba cgbb cgbc cgbd cgb agb gbp` 一次检查十种机型及修订版，其中 `cgb` 对应 CGB-E。

验证程序会检查模拟器里每一次刷新。画质工具同时使用缩放后的源亮度和四灰阶目标作为参考，计算 PSNR、SSIM、平滑后的亮度误差和时间上的变化。`sample_hold` 还会按每个像素显示不同灰阶的实际时长累计误差。可选用 FFmpeg 和 Netflix VMAF 交叉检查。详见[画质测量](docs/quality.md)、[测试记录](docs/validation.md)和[播放器原理](docs/format.md)。

## 怎样判断一版是否更好

1. **先查掉帧和音画同步。** 默认版在初代机单倍速仿真中完成了 13,086 次刷新，每次画面都符合计划。最忙的解码窗口还留出 20 条扫描线，约 2.17 毫秒。验证程序只在开机时定位一次，播放中不会重新对齐来掩盖掉帧。跳转、暂停和静音恢复还要对照连续播放时同一位置的波形。
2. **再查编码损失。** 对照转换后的四灰阶目标，看 `against_four_shades.changed_pixels`。两款剪影和渐变卡带的改动均为零。真人 MV 的完整版保留了全部 5,301 帧，合并相似图块后约 3.11% 的像素改变了灰阶。63 秒片段版可用来观察没有这一步损失时的细节。比较它们时给两次测量都加上 `--frames 0 1575`。
3. **分别看轮廓、明暗和闪烁。** 像素级分数会惩罚固定网点，平滑后更容易看出网点还原的明暗。月亮附近的第 3,151 帧，渐变版把平滑 SSIM 从 0.2944 提高到 0.9123。用同一画面的两种网点相位做对照实验，逐帧交替时静区翻转率增加到原来的 49 倍，平均 VMAF 却不变。建议同时检查静区翻转率、闪回率和实际播放效果。

## 怎样排查高频毛刺

先在 [SameBoy](https://sameboy.github.io/) 中分别用 Game Boy 和 Game Boy Color 播放同一张卡带。初代机每秒约输出 18,396 个采样点，每条扫描线可调一次增益。兼容的彩色机可读取额外采样点，达到每秒约 36,792 个采样点。默认增强音轨的输入仍经过低通滤波。想听原曲中 9 kHz 以上的成分，可以在彩色机上对比 `--audio-mode wide`。

四位振幅量化会带来噪声。另一个实测影响很大的因素是波表声道读取新数据的时机。BGB 1.5.7 彩色模式下，旧播放器写入的新数据可能提前一轮影响输出。现在启动时会检测这一行为，必要时使用两个方波声道。旧版和修正版在 BGB 录音中的 5–8 kHz 残差相对通带功率从 −14.02 dB 降到 −29.91 dB。BGB 强制初代机模式仍可能有杂音。上述数字来自模拟器数字录音，实机的耳机、扬声器和模拟电路还需单独测量。

## 贡献与致谢

- **[Dwscdv3](https://github.com/Dwscdv3)** 发起并维护项目，编写了原版 [BadBoy](https://github.com/Dwscdv3/BadBoy) 的播放器和转换器，设计了双缓冲与共享图块字典，提出按相似度合并图块的方案，并通过试听发现了高频毛刺。
- **OpenAI Codex（GPT-6.3 Astra）** 承担了 GBMediaPlayer v1.0.0 的主要重构和实现工作，包括逐扫描线播放循环、同步 PCM 音频、视频编码与压缩、模拟器回归测试、画质和音质分析工具，以及技术文档。开发过程见[对话记录](docs/development.zh-CN.md)。
- **[あにら さん](https://www.nicovideo.jp/watch/sm8628149)** 制作了本项目最初想在 Game Boy 上播放的 Bad Apple!! 影绘 PV。

[项目许可](LICENSE)适用于项目代码，音乐、视频与模拟器的权利归各自作者所有。
