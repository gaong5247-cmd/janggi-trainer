# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional, best-effort live self-play spectator. No search or model imports."""
import json
import multiprocessing
import os
import queue
import re
import time
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets" / "janggi" / "pieces.json"
PIECES = "PNBRACKpnbrack"
MOVE = re.compile(r"([a-i])(10|[1-9])([a-i])(10|[1-9])$")


def parse_fen(fen):
    fields = fen.split()
    ranks = fields[0].split("/")
    if len(ranks) != 10 or fields[1] not in ("w", "b"):
        raise ValueError("invalid Janggi FEN")
    board = []
    for rank in ranks:
        row = []
        for c in rank:
            if c.isdigit():
                row.extend([None] * int(c))
            else:
                c = c.translate(str.maketrans("EHeh", "BNbn"))
                if c not in PIECES:
                    raise ValueError("unknown piece: " + c)
                row.append(c)
        if len(row) != 9:
            raise ValueError("invalid Janggi rank")
        board.append(row)
    return board, fields[1]


def move_squares(move):
    m = MOVE.fullmatch(move or "")
    if not m:
        return ()
    a, b, c, d = m.groups()
    return ((ord(a)-97, 10-int(b)), (ord(c)-97, 10-int(d)))


def game_view(g, cur, status="playing"):
    return dict(id=g["id"].rsplit(":", 1)[-1], fen=cur,
                ply=len(g["moves"]), last=g["moves"][-1] if g["moves"] else "",
                status=status)


def default_watch():
    if os.environ.get("CI"):
        return False
    return os.name == "nt" or bool(os.environ.get("DISPLAY")) or os.sys.platform == "darwin"


class LiveViewer:
    """Bounded local IPC; a slow/closed window never waits on the trainer."""
    def __init__(self, enabled):
        self.process = self.messages = None
        self.last = 0.0
        if enabled:
            try:
                ctx = multiprocessing.get_context("spawn")
                self.messages = ctx.Queue(maxsize=2)
                self.messages.cancel_join_thread()
                self.process = ctx.Process(target=viewer_main, args=(self.messages,),
                                           name="Janggi spectator", daemon=True)
                self.process.start()
            except (OSError, RuntimeError) as e:
                print(f"live viewer unavailable: {e}", flush=True)
                self.close()

    def publish(self, games, *, launched, complete, truncated, rows, total, visits):
        if not self.process or not self.process.is_alive():
            return
        now = time.monotonic()
        if now - self.last < .10:
            return
        self.last = now
        payload = dict(games=games, launched=launched, complete=complete,
                       truncated=truncated, rows=rows, total=total, visits=visits)
        try:
            self.messages.put_nowait(payload)
        except queue.Full:
            # Drop this frame instead of blocking or affecting search.
            pass
        except (OSError, ValueError):
            pass

    def close(self):
        if self.process is not None and self.process.pid is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=.25)
        if self.messages is not None:
            self.messages.close()
        self.process = self.messages = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def viewer_main(messages):
    try:
        import tkinter as tk
        from tkinter import ttk
        root = tk.Tk()
    except Exception as e:
        print(f"live viewer unavailable (self-play continues): {e}", flush=True)
        return
    root.title("Janggi Zero | 실시간 자가대국")
    root.configure(bg="#172522")
    root.resizable(False, False)
    size, margin = 64, 39
    width, height = 8*size+2*margin, 9*size+2*margin

    title = tk.Frame(root, bg="#172522")
    title.pack(fill="x", padx=20, pady=(15, 8))
    tk.Label(title, text="JANGGI ZERO", foreground="#e9e6d7",
             background="#172522", font=("Segoe UI", 16, "bold")).pack(side="left")
    tk.Label(title, text="실시간 자가대국", fg="#a4c7b5", bg="#172522",
             font=("Malgun Gothic", 11)).pack(side="right")
    body = tk.Frame(root, bg="#172522")
    body.pack(padx=20, pady=(0, 15))
    canvas = tk.Canvas(body, width=width, height=height, bg="#e6bf82",
                       highlightthickness=0)
    canvas.pack(side="left")
    side = tk.Frame(body, bg="#243630", width=228, height=height)
    side.pack(side="left", fill="y", padx=(14, 0))
    side.pack_propagate(False)
    stats = tk.StringVar(value="대국을 기다리는 중…")
    tk.Label(side, textvariable=stats, bg="#243630", fg="#f4eee3",
             justify="left", anchor="w", font=("Malgun Gothic", 10)).pack(fill="x", padx=12, pady=14)
    progress = ttk.Progressbar(side, maximum=1, mode="determinate")
    progress.pack(fill="x", padx=12)
    tk.Label(side, text="관전할 대국", bg="#243630", fg="#a4c7b5",
             anchor="w", font=("Malgun Gothic", 10, "bold")).pack(fill="x", padx=12, pady=(16,5))
    listing = tk.Listbox(side, height=12, bg="#172522", fg="#f4eee3", selectbackground="#427d65",
                         highlightthickness=0, borderwidth=0, font=("Malgun Gothic", 10), exportselection=False)
    listing.pack(fill="both", expand=True, padx=12)
    info = tk.StringVar(value="대국 선택 후 관전")
    tk.Label(side, textvariable=info, bg="#243630", fg="#e9e6d7",
             justify="left", anchor="w", font=("Malgun Gothic", 10)).pack(fill="x", padx=12, pady=12)
    paused = tk.BooleanVar(value=False)
    tk.Checkbutton(side, text="화면만 일시정지", variable=paused, bg="#243630",
                   fg="#f4eee3", activebackground="#243630", activeforeground="#fff",
                   selectcolor="#172522", font=("Malgun Gothic", 10)).pack(anchor="w", padx=9)
    tk.Label(side, text="창을 닫아도 학습은 계속됩니다.", bg="#243630", fg="#a4c7b5",
             wraplength=198, font=("Malgun Gothic", 9)).pack(padx=12, pady=10)
    images = {}
    try:
        images = {p: tk.PhotoImage(master=root, data=v) for p, v in json.loads(ASSETS.read_text()).items()}
        if set(images) != set(PIECES):
            raise ValueError("incomplete piece set")
    except Exception as e:
        print(f"viewer artwork unavailable; using text pieces: {e}", flush=True)
        images = {}
    credit = "기물: Leo Ha (Yeo123) / PyChess · GFDL" if images else "기물 이미지 로드 실패 · 문자 기물 표시"
    tk.Label(root, text=credit, bg="#172522", fg="#a4c7b5",
             font=("Malgun Gothic", 9)).pack(pady=(0, 8))

    def xy(col, row):
        return margin+col*size, margin+row*size

    def paint(g=None):
        canvas.delete("all")
        canvas.create_rectangle(9, 9, width-9, height-9, outline="#98602d", width=2)
        for i in range(9):
            x, y = xy(i, 0)
            canvas.create_line(x, y, x, xy(i, 9)[1], fill="#694b30", width=2)
            canvas.create_text(x, 12, text=chr(97+i), fill="#694b30")
        for i in range(10):
            x, y = xy(0, i)
            canvas.create_line(x, y, xy(8, i)[0], y, fill="#694b30", width=2)
            canvas.create_text(17, y, text=str(10-i), fill="#694b30")
        for top in (0, 7):
            canvas.create_line(*xy(3, top), *xy(5, top+2), fill="#694b30", width=2)
            canvas.create_line(*xy(5, top), *xy(3, top+2), fill="#694b30", width=2)
        if not g:
            canvas.create_text(width/2, height/2, text="자가대국 준비 중", font=("Malgun Gothic", 18, "bold"), fill="#52391d")
            return
        board, turn = parse_fen(g["fen"])
        for col, row in move_squares(g["last"]):
            x, y = xy(col, row)
            canvas.create_rectangle(x-28, y-28, x+28, y+28, fill="#f1da7c", outline="#b97723", width=2)
        labels = dict(p="卒", n="馬", b="象", r="車", a="士", c="包", k="漢")
        for row, rank in enumerate(board):
            for col, piece in enumerate(rank):
                if not piece:
                    continue
                x, y = xy(col, row)
                if images:
                    canvas.create_image(x, y, image=images[piece])
                else:
                    color = "#145e9a" if piece.isupper() else "#a02d2d"
                    radius = 28 if piece.lower()=="k" else 23
                    canvas.create_oval(x-radius,y-radius,x+radius,y+radius,fill="#fff8dc",outline=color,width=3)
                    canvas.create_text(x,y,text="楚" if piece=="K" else labels[piece.lower()],fill=color,font=("Malgun Gothic",21,"bold"))
        turn_text = "초(楚)" if turn=="w" else "한(漢)"
        status = {"playing":"진행 중", "finished":"종료", "capped":"수 제한 종료"}[g["status"]]
        last = g["last"] or "-"
        if len(move_squares(last))==2 and move_squares(last)[0]==move_squares(last)[1]:
            last += " (한 수 쉼)"
        info.set(f'대국 #{g["id"]} · {status}\n{g["ply"]}수 (ply) · {turn_text} 차례\n최근 수: {last}')

    latest = None
    rendered = None
    visible = []
    selected = None

    def choose(_=None):
        nonlocal selected
        sel = listing.curselection()
        if sel and sel[0] < len(visible):
            selected = visible[sel[0]]["id"]
            paint(visible[sel[0]])

    listing.bind("<<ListboxSelect>>", choose)

    def refresh():
        nonlocal latest, rendered, visible, selected
        try:
            while True:
                latest = messages.get_nowait()
        except queue.Empty:
            pass
        except (EOFError, OSError):
            root.destroy()
            return
        if latest is not None and latest is not rendered and not paused.get():
            rendered = data = latest
            stats.set(f'시작 {data["launched"]}/{data["total"]} · 완료 {data["complete"]}\n수 제한 {data["truncated"]} · {data["visits"]} visits\n학습 포지션 {data["rows"]:,}개')
            progress.configure(maximum=max(1, data["total"]), value=data["complete"]+data["truncated"])
            games = data["games"]
            if games:
                visible = games
                ids = [g["id"] for g in games]
                if selected not in ids:
                    selected = next((g["id"] for g in games if g["status"]=="playing"), ids[0])
                i = ids.index(selected)
                offset = listing.yview()[0]
                listing.delete(0, "end")
                for g in games:
                    suffix = "진행" if g["status"]=="playing" else "종료"
                    listing.insert("end", f'#{g["id"]}  ·  {g["ply"]} ply  ·  {suffix}')
                listing.selection_set(i)
                listing.yview_moveto(offset)
                listing.see(i)
                paint(games[i])
        root.after(100, refresh)

    paint()
    root.after(100, refresh)
    root.mainloop()
