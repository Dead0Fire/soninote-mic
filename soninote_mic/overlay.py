"""Small always-on-top dictation bar (bottom centre). Never takes focus."""
import ctypes
import queue
import threading
import tkinter as tk

GWL_EXSTYLE = -20
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000


class DictationBar:
    def __init__(self) -> None:
        self.q: queue.SimpleQueue = queue.SimpleQueue()
        self.ready = threading.Event()
        threading.Thread(target=self._run, daemon=True, name="dictation-bar").start()
        self.ready.wait(3)

    def show(self, text: str, color: str = "#1F2937", hide_ms: int = 0) -> None:
        self.q.put((text, color, hide_ms))

    def hide(self) -> None:
        self.q.put(None)

    def _run(self) -> None:
        root = self.root = tk.Tk()
        root.withdraw()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.92)
        self.label = tk.Label(root, text="", font=("Microsoft YaHei UI", 11), fg="white", bg="#1F2937",
                              padx=16, pady=7, wraplength=640, justify="left")
        self.label.pack()
        self._mapped = False
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
        style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        ctypes.windll.user32.SetWindowLongW(
            hwnd, GWL_EXSTYLE,
            style | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT | WS_EX_LAYERED)
        self._hide_job = None
        self.hwnd = hwnd
        # map once invisibly at startup so later shows never go through Tk (which could activate)
        root.attributes("-alpha", 0.0)
        root.geometry("1x1+0+0")
        root.deiconify()
        root.update()
        ctypes.windll.user32.ShowWindow(hwnd, 0)
        root.attributes("-alpha", 0.92)
        self._mapped = True
        self.ready.set()
        root.after(50, self._poll)
        root.mainloop()

    def _poll(self) -> None:
        try:
            while True:
                item = self.q.get_nowait()
                if item is None:
                    self._set_visible(False)
                    continue
                text, color, hide_ms = item
                self.label.config(text=text, bg=color)
                self.root.update_idletasks()
                w, h = self.root.winfo_reqwidth(), self.root.winfo_reqheight()
                sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
                self.root.geometry(f"{w}x{h}+{(sw - w) // 2}+{sh - h - 90}")
                self._set_visible(True)
                if self._hide_job:
                    self.root.after_cancel(self._hide_job)
                    self._hide_job = None
                if hide_ms:
                    self._hide_job = self.root.after(hide_ms, lambda: self._set_visible(False))
        except queue.Empty:
            pass
        self.root.after(50, self._poll)

    def _set_visible(self, visible: bool) -> None:
        user = ctypes.windll.user32
        if visible:
            if not self._mapped:
                # map once through Tk (window has NOACTIVATE style), afterwards only ShowWindow
                self.root.deiconify()
                self._mapped = True
            user.ShowWindow(self.hwnd, 4)  # SW_SHOWNOACTIVATE
            user.SetWindowPos(self.hwnd, -1, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010)  # TOPMOST, NOSIZE|NOMOVE|NOACTIVATE
        else:
            user.ShowWindow(self.hwnd, 0)  # SW_HIDE
