"""Modal notifications in the same palette as the main window."""
import tkinter as tk
from tkinter import ttk

from .palette import BG_PANEL, FG, ACCENT


def _prompt(title, message, parent=None, confirm=False):
    top = tk.Toplevel(parent)
    top.withdraw()
    owner = parent or top.master
    previous = owner.grab_current()
    top.transient(owner)
    top.title(title)
    top.configure(bg=BG_PANEL, padx=22, pady=18)
    top.resizable(False, False)
    answer = False

    def accept():
        nonlocal answer
        answer = True
        top.destroy()

    tk.Label(top, text=title, bg=BG_PANEL, fg=ACCENT, font=("Segoe UI", -19, "bold"),
             justify="left", wraplength=420).pack(anchor="w")
    tk.Label(top, text=message, bg=BG_PANEL, fg=FG, font=("Segoe UI", -15),
             justify="left", wraplength=420).pack(anchor="w", pady=(8, 20))
    row = tk.Frame(top, bg=BG_PANEL)
    row.pack(fill="x")
    primary = ttk.Button(row, text="Да" if confirm else "ОК", command=accept, style="Accent.TButton")
    primary.pack(side="right")
    initial = primary
    if confirm:
        initial = ttk.Button(row, text="Отмена", command=top.destroy)
        initial.pack(side="right", padx=8)
    top.bind("<Escape>", lambda event: top.destroy())
    top.bind("<Return>", lambda event: event.widget.invoke() if isinstance(event.widget, ttk.Button) else None)
    top.update_idletasks()
    x = owner.winfo_rootx() + (owner.winfo_width() - top.winfo_reqwidth()) // 2
    y = owner.winfo_rooty() + (owner.winfo_height() - top.winfo_reqheight()) // 2
    top.geometry(f"{x:+d}{y:+d}")
    top.deiconify()
    top.grab_set()
    initial.focus_set()
    owner.wait_window(top)
    if previous and previous.winfo_exists():
        previous.grab_set()
    return answer


def askyesno(title, message, parent=None):
    return _prompt(title, message, parent, confirm=True)


showerror = showwarning = showinfo = _prompt
