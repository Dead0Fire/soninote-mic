"""SoniNote Windows Virtual Microphone Desktop GUI (Tkinter + MTA BLE worker)."""
from __future__ import annotations

import asyncio
import ctypes
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
from typing import Optional

from .app import SoniNoteMicBridge
from .audio_out import VirtualMicOutput, find_output_device
from .dsp import DspConfig, SpeechDsp


class SoniNoteGuiApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("SoniNote 虚拟麦克风")
        self.root.resizable(False, False)
        self.root.configure(bg="#181A20")

        # Worker state
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None
        self._bridge: Optional[SoniNoteMicBridge] = None
        self._dsp: Optional[SpeechDsp] = None
        self._output: Optional[VirtualMicOutput] = None
        self._status_text = "已停止"
        self._status_color = "#8A94A6"

        # UI variables
        self.preset_var = tk.StringVar(value="asr")
        self.gain_var = tk.IntVar(value=3)
        self.output_db_var = tk.DoubleVar(value=2.0)
        self.device_mode_var = tk.StringVar(value="vbcable")
        self.auto_delete_var = tk.BooleanVar(value=False)

        self._build_ui()
        self._center_window(420, 460)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_ui()

    def _center_window(self, w: int, h: int) -> None:
        self.root.update_idletasks()
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        x = (sw - w) // 2
        y = (sh - h) // 2
        self.root.geometry(f"{w}x{h}+{x}+{y}")

    def _build_ui(self) -> None:
        bg = "#181A20"
        card_bg = "#222630"
        fg = "#F0F4F8"
        muted = "#9AA4B2"

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TCombobox", fieldbackground="#2B303C", background="#2B303C", foreground=fg)

        # Header
        header = tk.Frame(self.root, bg=bg, padx=20, pady=16)
        header.pack(fill="x")

        title_row = tk.Frame(header, bg=bg)
        title_row.pack(fill="x")
        tk.Label(
            title_row, text="SoniNote 虚拟麦克风", font=("Microsoft YaHei UI", 15, "bold"), bg=bg, fg=fg
        ).pack(side="left")

        self.dot_canvas = tk.Canvas(title_row, width=12, height=12, bg=bg, highlightthickness=0)
        self.dot_canvas.pack(side="right", padx=(6, 0), pady=4)
        self.dot_id = self.dot_canvas.create_oval(2, 2, 10, 10, fill=self._status_color, outline="")

        self.status_lbl = tk.Label(
            title_row, text=self._status_text, font=("Microsoft YaHei UI", 9), bg=bg, fg=muted
        )
        self.status_lbl.pack(side="right")

        # Main action button
        btn_frame = tk.Frame(self.root, bg=bg, padx=20)
        btn_frame.pack(fill="x")
        self.toggle_btn = tk.Button(
            btn_frame,
            text="▶  启动麦克风",
            font=("Microsoft YaHei UI", 13, "bold"),
            bg="#22C55E",
            fg="#FFFFFF",
            activebackground="#16A34A",
            activeforeground="#FFFFFF",
            relief="flat",
            cursor="hand2",
            height=2,
            command=self._toggle,
        )
        self.toggle_btn.pack(fill="x")

        # Meter card
        meter_card = tk.Frame(self.root, bg=card_bg, padx=14, pady=12)
        meter_card.pack(fill="x", padx=20, pady=(14, 10))

        meter_top = tk.Frame(meter_card, bg=card_bg)
        meter_top.pack(fill="x")
        tk.Label(meter_top, text="实时输入音量", font=("Microsoft YaHei UI", 9), bg=card_bg, fg=muted).pack(side="left")
        self.db_lbl = tk.Label(meter_top, text="-90.0 dB", font=("Consolas", 9), bg=card_bg, fg=fg)
        self.db_lbl.pack(side="right")

        self.meter_canvas = tk.Canvas(meter_card, height=16, bg="#12141A", highlightthickness=0)
        self.meter_canvas.pack(fill="x", pady=(6, 6))
        self.meter_bar = self.meter_canvas.create_rectangle(0, 0, 0, 16, fill="#22C55E", outline="")

        self.info_lbl = tk.Label(
            meter_card,
            text="点击上方按钮连接 CB08 录音卡",
            font=("Microsoft YaHei UI", 8),
            bg=card_bg,
            fg=muted,
            anchor="w",
        )
        self.info_lbl.pack(fill="x")

        # Settings card
        cfg_card = tk.Frame(self.root, bg=card_bg, padx=14, pady=12)
        cfg_card.pack(fill="x", padx=20, pady=(0, 14))

        # Preset row
        tk.Label(cfg_card, text="收音模式", font=("Microsoft YaHei UI", 9), bg=card_bg, fg=muted).grid(
            row=0, column=0, sticky="w", pady=5
        )
        preset_frame = tk.Frame(cfg_card, bg=card_bg)
        preset_frame.grid(row=0, column=1, sticky="e", pady=5)
        for text, val in [("转文字推荐", "asr"), ("会议降噪", "denoise"), ("原始", "raw")]:
            tk.Radiobutton(
                preset_frame,
                text=text,
                variable=self.preset_var,
                value=val,
                bg=card_bg,
                fg=fg,
                selectcolor="#2B303C",
                activebackground=card_bg,
                activeforeground=fg,
                font=("Microsoft YaHei UI", 8),
                command=self._apply_live_dsp,
            ).pack(side="left", padx=(4, 0))

        # Hardware gain row
        tk.Label(cfg_card, text="硬件增益", font=("Microsoft YaHei UI", 9), bg=card_bg, fg=muted).grid(
            row=1, column=0, sticky="w", pady=5
        )
        gain_frame = tk.Frame(cfg_card, bg=card_bg)
        gain_frame.grid(row=1, column=1, sticky="e", pady=5)
        for text, val in [("低 (1)", 1), ("中 (2)", 2), ("高 (3)", 3)]:
            tk.Radiobutton(
                gain_frame,
                text=text,
                variable=self.gain_var,
                value=val,
                bg=card_bg,
                fg=fg,
                selectcolor="#2B303C",
                activebackground=card_bg,
                activeforeground=fg,
                font=("Microsoft YaHei UI", 8),
            ).pack(side="left", padx=(6, 0))

        # Output volume slider
        tk.Label(cfg_card, text="输出增益", font=("Microsoft YaHei UI", 9), bg=card_bg, fg=muted).grid(
            row=2, column=0, sticky="w", pady=5
        )
        vol_frame = tk.Frame(cfg_card, bg=card_bg)
        vol_frame.grid(row=2, column=1, sticky="ew", pady=5)
        self.vol_lbl = tk.Label(vol_frame, text="+2.0 dB", font=("Consolas", 8), bg=card_bg, fg=fg, width=7)
        self.vol_lbl.pack(side="right")
        tk.Scale(
            vol_frame,
            from_=-6.0,
            to=12.0,
            resolution=0.5,
            orient="horizontal",
            variable=self.output_db_var,
            showvalue=False,
            bg=card_bg,
            fg=fg,
            troughcolor="#12141A",
            highlightthickness=0,
            length=175,
            command=lambda _v: self._apply_live_dsp(),
        ).pack(side="right", padx=(0, 6))

        # Output target (strictly VB-Cable only; never touch user's normal speakers)
        tk.Label(cfg_card, text="输出通道", font=("Microsoft YaHei UI", 9), bg=card_bg, fg=muted).grid(
            row=3, column=0, sticky="w", pady=5
        )
        tk.Label(
            cfg_card,
            text="仅输出至 VB-Cable 虚拟麦（不干扰扬声器）",
            font=("Microsoft YaHei UI", 8),
            bg=card_bg,
            fg="#22C55E",
        ).grid(row=3, column=1, sticky="e", pady=5)

        # Auto-delete checkbox
        tk.Checkbutton(
            cfg_card,
            text="停止时自动删除机身本次临时录音文件",
            variable=self.auto_delete_var,
            bg=card_bg,
            fg=muted,
            selectcolor="#2B303C",
            activebackground=card_bg,
            activeforeground=fg,
            font=("Microsoft YaHei UI", 8),
        ).grid(row=4, column=0, columnspan=2, sticky="w", pady=(8, 0))

        cfg_card.columnconfigure(1, weight=1)

        # Footer hint
        tk.Label(
            self.root,
            text="麦克风选 CABLE Output (VB-Audio Virtual Cable) · 录音卡请切至会议模式",
            font=("Microsoft YaHei UI", 8),
            bg=bg,
            fg="#6B7280",
        ).pack(pady=(0, 10))

    def _build_dsp_config(self) -> DspConfig:
        mode = self.preset_var.get()
        out_db = float(self.output_db_var.get())
        if mode == "raw":
            return DspConfig(
                enable_hpf=False, enable_eq=False, enable_denoise=False, enable_agc=False, output_gain_db=out_db
            )
        if mode == "denoise":
            return DspConfig(
                enable_hpf=True, enable_eq=True, enable_denoise=True, enable_agc=True, output_gain_db=out_db
            )
        # Default "asr": HPF + presence EQ + AGC, no spectral subtraction (preserves consonants for ASR)
        return DspConfig(
            enable_hpf=True, enable_eq=True, enable_denoise=False, enable_agc=True, output_gain_db=out_db
        )

    def _apply_live_dsp(self) -> None:
        db = float(self.output_db_var.get())
        self.vol_lbl.configure(text=f"{db:+.1f} dB")
        if self._dsp is not None:
            cfg = self._build_dsp_config()
            self._dsp.cfg.enable_hpf = cfg.enable_hpf
            self._dsp.cfg.enable_eq = cfg.enable_eq
            self._dsp.cfg.enable_denoise = cfg.enable_denoise
            self._dsp.cfg.enable_agc = cfg.enable_agc
            self._dsp.cfg.output_gain_db = cfg.output_gain_db

    def _toggle(self) -> None:
        if self._running:
            self._stop_mic()
        else:
            self._start_mic()

    def _start_mic(self) -> None:
        self._running = True
        self.toggle_btn.configure(text="■  停止麦克风", bg="#EF4444", activebackground="#DC2626")
        self._status_text = "正在扫描连接..."
        self._status_color = "#F59E0B"

        gain = int(self.gain_var.get())
        auto_delete = bool(self.auto_delete_var.get())
        dev_query = None if self.device_mode_var.get() == "vbcable" else "default"
        dsp_cfg = self._build_dsp_config()

        self._worker_thread = threading.Thread(
            target=self._run_worker,
            args=(dev_query, dsp_cfg, gain, auto_delete),
            daemon=True,
        )
        self._worker_thread.start()

    def _stop_mic(self) -> None:
        self._running = False
        self._status_text = "正在停止..."
        self._status_color = "#F59E0B"
        if self._bridge is not None:
            self._bridge.request_stop()
        self.toggle_btn.configure(text="▶  启动麦克风", bg="#22C55E", activebackground="#16A34A")

    def _run_worker(self, dev_query: Optional[str], dsp_cfg: DspConfig, gain: int, auto_delete: bool) -> None:
        # Critical on Windows: initialize COM as MTA on this non-GUI worker thread for Bleak WinRT
        if sys.platform == "win32":
            try:
                ctypes.windll.ole32.CoInitializeEx(None, 0)
            except Exception:
                pass

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        output: Optional[VirtualMicOutput] = None
        try:
            dev_idx = find_output_device(None)
            if dev_idx is None:
                raise RuntimeError("未检测到 VB-Cable，请先安装 VBCABLE 驱动")
            output = VirtualMicOutput(device=dev_idx, sample_rate=48000)
            dsp = SpeechDsp(dsp_cfg)
            bridge = SoniNoteMicBridge(output=output, dsp=dsp, hw_gain=gain, auto_delete=auto_delete)
            self._output = output
            self._dsp = dsp
            self._bridge = bridge

            output.start()
            loop.run_until_complete(bridge.run_forever())
        except Exception as exc:
            self._status_text = f"异常: {exc}"
            self._status_color = "#EF4444"
        finally:
            if output is not None:
                output.close()
            self._bridge = None
            self._dsp = None
            self._output = None
            loop.close()
            self._running = False
            self._status_text = "已停止"
            self._status_color = "#8A94A6"

    def _poll_ui(self) -> None:
        bridge = self._bridge
        dsp = self._dsp
        output = self._output

        if self._running and bridge is not None and dsp is not None and output is not None:
            streaming = (time.monotonic() - bridge._last_audio_ts) < 1.5 and bridge._decoder.frames_decoded > 0
            if streaming:
                self._status_text = "推流中"
                self._status_color = "#22C55E"
            else:
                self._status_text = "连接中..."
                self._status_color = "#F59E0B"

            db = dsp.last_rms_db if streaming else -90.0
            self.db_lbl.configure(text=f"{db:5.1f} dB")
            w = self.meter_canvas.winfo_width() or 350
            ratio = max(0.0, min(1.0, (db + 60.0) / 60.0))
            bar_color = "#22C55E" if db < -10 else ("#F59E0B" if db < -3 else "#EF4444")
            self.meter_canvas.coords(self.meter_bar, 0, 0, int(w * ratio), 16)
            self.meter_canvas.itemconfigure(self.meter_bar, fill=bar_color)
            self.info_lbl.configure(
                text=f"输出: {output.device_name[:26]} | 帧:{bridge._decoder.frames_decoded} | 缓冲:{output.buffer_ms:.0f}ms | 续流:{bridge.restarts}"
            )
        else:
            self.db_lbl.configure(text="-90.0 dB")
            self.meter_canvas.coords(self.meter_bar, 0, 0, 0, 16)
            if not self._running:
                self.toggle_btn.configure(text="▶  启动麦克风", bg="#22C55E", activebackground="#16A34A")
                self.info_lbl.configure(text="点击上方按钮连接 CB08 录音卡")

        self.status_lbl.configure(text=self._status_text)
        self.dot_canvas.itemconfigure(self.dot_id, fill=self._status_color)
        self.root.after(100, self._poll_ui)

    def _on_close(self) -> None:
        self._stop_mic()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.5)
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    SoniNoteGuiApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
