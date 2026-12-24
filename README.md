# soninote-mic

把 **SoniNote（声云 W20 / CB08 / QS668）AI 录音卡** 通过蓝牙 BLE 实时推流改造成 **Windows 系统级无线虚拟麦克风**，自带无黑框桌面控制面板与实时人声增强 DSP。

> Turn your **SoniNote (W20 / CB08 / QS668)** BLE voice recorder card into a real-time Windows virtual microphone with a clean desktop GUI and speech DSP pipeline.

<p align="center">
  <img src="docs/gui-preview.png" alt="SoniNote 虚拟麦克风桌面界面" width="420" />
</p>

---

## 核心特性

- **开箱即用桌面界面**：一键启动/停止、实时音量电平条、缓冲与续流状态显示，无黑框常驻。
- **零 `opus.dll` 依赖**：直接通过 PyAV (`libopus`) 将 BLE `0xAE22` 推送的 40 字节/20 ms 裸 Opus 帧实时解码为 **48 kHz 浮点音频**，原生匹配 Windows 音频引擎。
- **针对语音转文字与会议优化的实时 DSP**：
  - **转文字推荐（默认）**：80 Hz 高通去低频轰鸣 + 3 kHz 清晰度 EQ + 人声门限 AGC + 软限幅（关闭频谱降噪以保留轻辅音，提升语音输入法/ASR 准确率）。
  - **会议降噪**：额外开启自适应频谱降噪，适合风扇/空调等嘈杂环境。
  - **原始直出**：关闭全部 DSP，保留原始解码音频。
- **稳定防掉链设计**：
  - 解决 Windows 下 PortAudio (COM STA) 与 Bleak WinRT (COM MTA) 的线程冲突；
  - 自动检测并复位录音卡残留的「录音中」状态（防止上次异常断开导致 `RT_START` 失效）；
  - **自动续流保活**：设备端单段超时停录或超过 5 秒无音频帧时自动续流，断线自动重连；
  - **绝不干扰正常扬声器**：严格只输出至 `CABLE Input (VB-Audio Virtual Cable)`；
  - **可选临时文件清理**：停止时仅精准删除本次当麦克风在机身存储产生的临时录音文件，不影响离线录音。

---

## 架构简图

```text
SoniNote 录音卡 (CB08 / W20 / QS668)
   │  BLE 0xAE22 (16 kHz / 16 kbps 裸 Opus, 40B / 20ms)
   ▼
soninote-mic (Windows WinRT BLE + PyAV 48 kHz 解码 + 实时 DSP)
   │  WASAPI 低延迟环形缓冲 (~120 ms)
   ▼
CABLE Input (VB-Audio Virtual Cable)
   │  虚拟音频线内部回环
   ▼
CABLE Output (VB-Audio Virtual Cable)  ──► 微信 / 腾讯会议 / Zoom / OBS / 语音输入法
```

---

## 完整使用步骤（Windows）

### 第 1 步：安装虚拟声卡 VB-Cable（仅需一次）

Windows 需要虚拟音频线将程序输出映射为系统麦克风：

1. 前往 [VB-Audio 官网](https://vb-audio.com/Cable/) 下载 **VB-CABLE Virtual Audio Device**（Windows 版）并解压。
2. 右键 **`VBCABLE_Setup_x64.exe`** → **以管理员身份运行** → 点击 **Install Driver**。
3. 安装后检查 **Windows 设置 → 系统 → 声音**：
   - 确保**输出设备（扬声器）**仍是你自己的正常扬声器（如 `扬声器 (Senary Audio)`，避免系统声音被切到 `CABLE Input`）；
   - 将**输入设备（麦克风）**选为 **`CABLE Output (VB-Audio Virtual Cable)`**（或在微信 / 会议软件里单独选择它）。

### 第 2 步：克隆仓库并安装依赖

要求 **Python 3.10+** 与支持蓝牙 BLE 的 Windows 10/11 电脑：

```powershell
git clone https://github.com/Dead0Fire/soninote-mic.git
cd soninote-mic

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 第 3 步：录音卡准备

1. **开机**：长按录音卡右键开机（短按亮屏）。
2. **切到「会议模式」**：机身侧面的模式切换键请切到**会议模式**（双模拟麦收音，关闭骨传导麦；通话/骨麦模式会导致声音发闷、识别率下降）。
3. **断开其他主机**：确认手机上的 SoniNote App 或其他电脑没有占用该录音卡（BLE 录音卡同时只能被一台设备连接）。

### 第 4 步：启动 SoniNote

双击桌面 **`SoniNote`**（或在项目目录运行）：

```powershell
.\.venv\Scripts\pythonw.exe -m soninote_mic.oneclick
```

启动后右下角托盘出现麦克风图标。右键图标可开启/暂停麦克风、同步离线录音、打开配置目录或退出。托盘提示变为「麦克风已开 · 中键听写」后即可使用。

---

## 日常使用（托盘入口）

程序启动后只有一个入口：右下角托盘的麦克风图标。

1. 双击桌面 `SoniNote`，托盘出现图标，麦克风自动连接。
2. **听写**：在任意输入框单击鼠标中键，说话，停顿 0.7 秒后文字自动上屏。
3. **暂停/开启麦克风**：右键托盘图标，选择「暂停麦克风」或「开启麦克风」。
4. **同步离线录音**：右键托盘图标，选择「同步离线录音」。默认启动时不同步。
5. **退出**：右键托盘图标，选择「退出」。

录音卡右键是录音卡自己的离线录音键。第一次按下开始离线录音，第二次按下保存。保存后虚拟麦克风自动暂停，避免录音卡再次震动并重新开始录音。需要继续听写时，从托盘菜单重新开启麦克风。

实时推流期间录音卡产生的临时文件会在停止推流后自动从卡上删除，不会占用卡空间，也不会被当成离线录音同步。

每次手动同步只处理最近 7 天内最新的 10 个文件。本地处理完成后立即删除 wav 和 json，只保留 Obsidian 笔记。

也可以双击 `run_voice_input.bat`，按住右 Ctrl 说话，松开后自动上屏。选中文字后按 F9 可执行纠错。

默认用中文优先识别混说内容，保留英文术语。整段英文可以用 `run_voice_input.bat --language English` 启动。

把 `voice_service.example.json` 复制到 `%LOCALAPPDATA%\SoniNote\config\voice_service.json`，再填写服务地址、证书和访问令牌文件。客户端通过 HTTPS 直连语音服务。服务私钥只保留在服务器上。

也支持 SSH 转发部署。语音识别默认使用本机端口 8765，文字纠错默认使用 8766。

多台电脑可以使用同一台 ASR 服务器。切换录音卡时，先在原电脑暂停或退出 SoniNote，再在另一台电脑启动。

把 `voice_profile.example.json` 复制到 `%LOCALAPPDATA%\SoniNote\config\voice_profile.json`。每次识别或校对时自动读取。

| 字段 | 用法 |
| :--- | :--- |
| `hotwords` | 加入常说的人名、软件名和术语。 |
| `replacements` | 把经常出现的固定错词映射到你确认的正确写法。 |
| `examples` | 填入 `{"before": "改前", "after": "改后"}`，让纠错模型参考你的语序。 |

个人词表和改句示例只保存在本机配置目录，不会进入 Git 仓库。

### 去语气词、离线兜底与快捷键

| 功能 | 说明 |
| :--- | :--- |
| 去语气词 | 识别后自动删除「嗯、呃、那个、就是说、然后然后」等口头禅和重复词，不改写原意。ASR 服务器可达时由服务器上的 Qwen3-0.6B 完成，本机不占内存。 |
| 离线兜底 | 服务器连不上时自动改用本机 SenseVoice-Small（sherpa-onnx）识别，再用本机 llama.cpp + Qwen3-0.6B 去语气词、补标点。两者都按需加载，空闲 90 秒后自动卸载。 |
| 直接上屏 | 通过 `SendInput` Unicode 键入，不占用剪贴板；底部悬浮条显示听写状态，不抢焦点。 |
| `Ctrl+Alt+Space` | 键盘开始 / 立刻结束听写（笔记本触控板无需鼠标中键）；`Esc` 取消当前听写。 |
| 边说边出字 | 说话期间每 0.85 秒在底部悬浮条实时显示稳定前缀（亮白）与变动尾部（浅灰）。 |
| `Ctrl+Alt+S` | 在「录音卡麦克风」和「电脑系统声音（WASAPI Loopback）」间一键切换，可转写会议/视频/播客。 |
| 语音快捷短语 | 托盘「管理语音快捷短语」编辑 `voice_shortcuts.json`，触发词自动注入热词，说出口自动展开。 |
| `Ctrl+Alt+L` | 从修改中学习：改好刚听写出的错词后选中整句按此键，自动写入 `replacements` 与热词表。 |
| `Ctrl+Alt+H` | 把选中的文字加入热词。托盘菜单也可从剪贴板添加或直接编辑热词表。 |
| `Ctrl+Alt+K` | 自动修正选中文字（未选中时为光标前一个词）里的相邻字母换位，如 `teh→the`、`nihoa→nihao`。 |

本机离线模型放在 `%LOCALAPPDATA%\SoniNote\local`：`llama/llama-server.exe`（llama.cpp Vulkan 版）、`Qwen3-0.6B-Q8_0.gguf`、`sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09/`。缺少时自动跳过对应步骤。

## 命令行模式（进阶）

如果不使用桌面界面，也可以通过 CLI 启动（支持同步录制 WAV 对比音质）：

```powershell
# 默认自动输出到 VB-Cable，硬件增益 3（高）
.\.venv\Scripts\python.exe -m soninote_mic.app

# 常用参数
.\.venv\Scripts\python.exe -m soninote_mic.app --no-denoise --output-db 2 --auto-delete
.\.venv\Scripts\python.exe -m soninote_mic.app --save-wav sample.wav
.\.venv\Scripts\python.exe -m soninote_mic.app --list-devices
```

| 参数 | 说明 |
| :--- | :--- |
| `--gain {1,2,3}` | 设置录音卡硬件增益（1=低，2=中，3=高，默认 `3`） |
| `--output-db FLOAT` | 额外软件输出音量微调（dB，默认 `0`） |
| `--no-denoise` | 关闭频谱降噪（推荐用于语音转文字） |
| `--no-agc` / `--no-eq` / `--raw` | 单独关闭 AGC/EQ 或关闭全部 DSP |
| `--auto-delete` | 退出时自动删除本次在机身存储产生的临时录音文件 |
| `--address MAC` | 指定录音卡蓝牙 MAC 地址（默认自动扫描 `CB08`/`QS668`/`0xAE20`） |
| `--device NAME` | 指定音频输出设备（默认自动选 `CABLE Input`，填 `default` 可扬声器试听） |

---

## 常见问题

- **扫描不到录音卡**：检查是否仍被手机 SoniNote App 或其他设备连着；关掉手机蓝牙并短按录音卡右键亮屏后再试。
- **开始录音后屏幕熄灭了**：正常省电行为，不会中断蓝牙推流。
- **为什么不用 USB 线直接当麦克风？**：该录音卡 USB 接口在硬件描述符中仅暴露 Mass Storage（U 盘）类，无 USB Audio 接口，实时音频流仅通过 BLE `0xAE22` 推送。

---

## 致谢与协议参考

- BLE 协议帧格式参考 [SonicloudTech/sonicloud_opensdk](https://github.com/SonicloudTech/sonicloud_opensdk)
- 灵感来源：[forrestchang/beanmic](https://github.com/forrestchang/beanmic)

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`LicenseRef-MITNC-1.0`)

