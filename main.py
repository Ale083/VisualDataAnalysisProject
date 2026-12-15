import tkinter as tk

import mw1
import mw2
import mw3_2
import mw3_1
import mw4_app

window = tk.Tk()
window.title("Visual Data Analysis")

tk.Button(
    window,
    text="Run MW.1 - Train",
    command=lambda: mw1.main("train"),
).pack(padx=30, pady=10)

tk.Button(
    window,
    text="Run MW.1 - Car",
    command=lambda: mw1.main("car"),
).pack(padx=30, pady=10)

tk.Button(
    window,
    text="Run MW.2.1 - Train",
    command=lambda: mw2.main("train", "2.1"),
).pack(padx=30, pady=10)

tk.Button(
    window,
    text="Run MW.2.1 - Car",
    command=lambda: mw2.main("car", "2.1"),
).pack(padx=30, pady=10)

tk.Button(
    window,
    text="Run MW.2.2 - Train",
    command=lambda: mw2.main("train", "2.2"),
).pack(padx=30, pady=10)

tk.Button(
    window,
    text="Run MW.2.2 - Car",
    command=lambda: mw2.main("car", "2.2"),
).pack(padx=30, pady=10)

tk.Button(
    window,
    text="Run MW.2.3 - Train",
    command=lambda: mw2.main("train", "2.3"),
).pack(padx=30, pady=10)

tk.Button(
    window,
    text="Run MW.2.3 - Car",
    command=lambda: mw2.main("car", "2.3"),
).pack(padx=30, pady=10)

tk.Button(
    window,
    text="Run MW.3.1 - Train",
    command=lambda: mw3_1.main("train"),
).pack(padx=30, pady=10)

tk.Button(
    window,
    text="Run MW.3.1 - Car",
    command=lambda: mw3_1.main("car"),
).pack(padx=30, pady=10)

tk.Button(
    window,
    text="Run MW.3.2 - Train",
    command=lambda: mw3_2.main("train"),
).pack(padx=30, pady=10)

tk.Button(
    window,
    text="Run MW.3.2 - Car",
    command=lambda: mw3_2.main("car"),
).pack(padx=30, pady=10)

tk.Button(
    window,
    text="Run MW.4 - Train",
    command=lambda: mw4_app.main("train"),
).pack(padx=30, pady=10)

tk.Button(
    window,
    text="Run MW.4 - Car",
    command=lambda: mw4_app.main("car"),
).pack(padx=30, pady=10)

window.mainloop()
