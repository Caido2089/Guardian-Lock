"""Visual components of the monitoring window."""
from math import cos, sin, tau
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageTk

from .palette import (BG, BG_PANEL, BG_INPUT, EDGE, HOVER, FG, FG_DIM, ACCENT,
                      ACTIVE, NOTICE, ALERT, PENDING)


def tile(master, fill, border, radius=10):
    # ttk repeats the centre of an image element. A tiny centre can turn
    # one panel repaint into over 100,000 native drawing calls on Windows.
    size = 2 * (radius + 1) + (192 if radius >= 16 else 48)
    image = Image.new("RGBA", (size * 4, size * 4))
    ImageDraw.Draw(image).rounded_rectangle((0, 0, size*4-1, size*4-1), radius*4,
                                            fill=fill, outline=border, width=4)
    return ImageTk.PhotoImage(image.resize((size, size), Image.Resampling.LANCZOS), master=master)


def theme(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    for key, value in (("selectBackground", ACCENT), ("selectForeground", BG),
                       ("highlightBackground", BG_PANEL), ("highlightColor", ACCENT)):
        root.option_add("*" + key, value)
    root.option_add("*TCombobox*Listbox.background", BG_INPUT)
    root.option_add("*TCombobox*Listbox.foreground", FG)
    style.configure("TCombobox", arrowcolor=ACCENT, background=BG_INPUT,
                    bordercolor=EDGE, lightcolor=EDGE, darkcolor=EDGE, padding=4)
    style.map("TCombobox", fieldbackground=[("readonly", BG_INPUT)],
              background=[("active", HOVER)], foreground=[("readonly", FG)],
              selectbackground=[("readonly", BG_INPUT)], selectforeground=[("readonly", FG)])
    style.map("Vertical.TScrollbar", background=[("active", HOVER), ("pressed", ACCENT)])
    root.skins = []
    for name, normal, hover, ink in (
        ("", BG_INPUT, HOVER, FG), ("Accent.", ACCENT, ACTIVE, BG),
        ("Danger.", EDGE, HOVER, ALERT),
        ("Quiet.", BG, BG_INPUT, FG_DIM), ("Chosen.", BG_INPUT, EDGE, ACCENT),
        ("Small.", BG_PANEL, BG_INPUT, FG_DIM),
    ):
        images = [tile(root, color, color) for color in (normal, hover)]
        images.append(tile(root, normal, FG))
        root.skins.extend(images)
        element = name + "Surface"
        style.element_create(element, "image", images[0], ("active", images[1]), ("focus", images[2]),
                             border=11, padding=0, sticky="news")
        key = name + "TButton"
        style.layout(key, [(element, {"sticky":"news", "children":[
            ("Button.padding", {"sticky":"news", "children":[("Button.label", {"sticky":"news"})]})
        ]})])
        style.configure(key, padding=(14, 10), width=0, foreground=ink, anchor="center",
                        font=("Segoe UI", -14, "bold" if name in ("Chosen.", "Accent.") else "normal"))
        style.map(key, foreground=[("disabled", FG_DIM)], background=[("focus", hover)])
    skin = tile(root, BG_PANEL, EDGE, 17)
    root.skins.append(skin)
    style.element_create("Card", "image", skin, border=18, sticky="news")
    style.layout("Card.TFrame", [("Card", {"sticky":"news"})])
    style.configure("Card.TFrame", background=BG)
    style.configure("Vertical.TScrollbar", troughcolor=BG_PANEL, background=BG_INPUT,
                    arrowcolor=FG_DIM, borderwidth=0, arrowsize=12)


def card(parent, pad=16):
    outer = ttk.Frame(parent, style="Card.TFrame")
    inner = tk.Frame(outer, bg=BG_PANEL)
    inner.pack(fill="both", expand=True, padx=pad, pady=pad)
    return outer, inner


def symbol(parent, code, size=17, color=ACCENT, bg=BG_PANEL):
    return tk.Label(parent, text=chr(code), font=("Segoe MDL2 Assets", -size),
                    bg=bg, fg=color, padx=0, pady=0)


class Seal(tk.Label):
    """Antialiased shield with a countdown arc. Render only on state changes."""
    def __init__(self, parent):
        super().__init__(parent, bg=BG_PANEL, bd=0)
        self.last = None
        self.size = 152
        self.paint(FG_DIM, None)
        parent.bind("<Configure>", self.fit)

    def fit(self, event=None):
        available = self.master.winfo_height() - sum(w.winfo_reqheight() for w in self.master.winfo_children()
                                       if w is not self) - 22
        size = min(210, max(32, available))
        if self.size != size:
            self.size = size
            self.paint(*self.last[:2])

    def paint(self, color, remaining):
        if self.last == (color, remaining, self.size):
            return
        self.last = (color, remaining, self.size)
        img = Image.new("RGB", (600, 600), BG_PANEL)
        draw = ImageDraw.Draw(img)
        def tint(f):
            return tuple(round(int(BG_PANEL[i:i+2],16)*(1-f) + int(color[i:i+2],16)*f)
                         for i in (1, 3, 5))
        for r in range(293, 0, -3):
            draw.ellipse((300-r, 300-r, 300+r, 300+r), fill=tint(.21*(1-r/294)**1.4))
        for r in (191, 233):
            draw.ellipse((300-r,300-r,300+r,300+r), outline=tint(.26), width=3)
        for i in range(60):
            a = tau*i/60
            inner = 254 if i%5 else 240
            draw.line([(300+r*sin(a),300-r*cos(a)) for r in (inner,268)],
                      fill=tint(.62 if i%5==0 else .30), width=5)
        if remaining is not None:
            draw.arc((63,63,537,537), -90, -90+3.6*remaining, fill=color, width=13)
        else:
            for a in (-80,100):
                draw.arc((65,65,535,535), a, a+66, fill=color, width=7)
        shield = [(300,171),(355,198),(411,214),(407,295),(397,333),(379,367),
                  (349,396),(300,426),(251,396),(221,367),(203,333),(193,295),
                  (189,214),(245,198),(300,171)]
        draw.polygon(shield, fill=tint(.20))
        draw.line(shield, fill=color, width=13, joint="curve")
        if color == ACCENT:
            draw.line([(247,294),(285,333),(355,258)], fill=color, width=19, joint="curve")
        elif color in (NOTICE, ALERT):
            draw.rounded_rectangle((289,237,311,310),10,fill=color)
            draw.ellipse((287,332,313,358), fill=color)
        else:
            draw.ellipse((270,234,330,294),outline=color,width=11)
            draw.arc((244,310,356,397),180,360,fill=color,width=11)
        self.photo = ImageTk.PhotoImage(img.resize((self.size,self.size), Image.Resampling.LANCZOS), master=self)
        self.configure(image=self.photo)
