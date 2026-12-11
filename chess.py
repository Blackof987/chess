#!/usr/bin/env python3
"""Terminal chess viewer: renders and validates a game stored in a moves file.

Usage: ./chess.py [--file PATH] [--ascii] [--no-color] [--debug]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass, field

FILES = "ABCDEFGH"
WHITE = "w"
BLACK = "b"

PIECE_NAMES = {"P": "pawn", "N": "knight", "B": "bishop", "R": "rook", "Q": "queen", "K": "king"}
GLYPHS = {"K": "♚", "Q": "♛", "R": "♜", "B": "♝", "N": "♞", "P": "♟"}
OUTLINE_GLYPHS = {"K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙"}
START_BOARD = (
    ("r", "n", "b", "q", "k", "b", "n", "r"),
    ("p", "p", "p", "p", "p", "p", "p", "p"),
    (".", ".", ".", ".", ".", ".", ".", "."),
    (".", ".", ".", ".", ".", ".", ".", "."),
    (".", ".", ".", ".", ".", ".", ".", "."),
    (".", ".", ".", ".", ".", ".", ".", "."),
    ("P", "P", "P", "P", "P", "P", "P", "P"),
    ("R", "N", "B", "Q", "K", "B", "N", "R"),
)
KNIGHT_DELTAS = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
KING_DELTAS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
DIAGONALS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
ORTHOGONALS = ((-1, 0), (1, 0), (0, -1), (0, 1))
ROOK_HOMES = {(7, 0): "Q", (7, 7): "K", (0, 0): "q", (0, 7): "k"}
MOVE_RE = re.compile(
    r"^([PNBRQK])?([A-H][1-8])[-x:]?([PNBRQK])?([A-H][1-8])(?:=?([NBRQKP]))?[+#!?]*$"
)
RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}


class MoveError(Exception):
    pass


@dataclass(frozen=True)
class Move:
    frm: tuple
    to: tuple
    promo: str | None = None
    special: str | None = None


@dataclass(frozen=True)
class Position:
    board: tuple
    turn: str
    castling: str
    ep: tuple | None
    halfmove: int
    fullmove: int


@dataclass
class Game:
    pos: Position
    last_move: Move | None = None
    last_desc: str = ""
    last_mover: str = ""
    over_kind: str | None = None
    status_lines: list[str] = field(default_factory=list)
    check_square: tuple | None = None
    error: tuple | None = None
    notice: str | None = None


def start_position():
    return Position(START_BOARD, WHITE, "KQkq", None, 0, 1)


def other(color):
    return BLACK if color == WHITE else WHITE


def piece_color(piece):
    return WHITE if piece.isupper() else BLACK


def square_to_rc(name):
    return 8 - int(name[1]), ord(name[0]) - ord("A")


def rc_to_square(square):
    r, c = square
    return FILES[c] + str(8 - r)


def position_key(pos):
    return pos.board, pos.turn, pos.castling, pos.ep


def find_king(pos, color):
    king = "K" if color == WHITE else "k"
    for r in range(8):
        for c in range(8):
            if pos.board[r][c] == king:
                return r, c
    return None


def is_attacked(board, square, by_color):
    r, c = square
    pawn = "P" if by_color == WHITE else "p"
    pawn_row = r + (1 if by_color == WHITE else -1)
    if 0 <= pawn_row < 8:
        for dc in (-1, 1):
            nc = c + dc
            if 0 <= nc < 8 and board[pawn_row][nc] == pawn:
                return True
    knight = "N" if by_color == WHITE else "n"
    for dr, dc in KNIGHT_DELTAS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == knight:
            return True
    king = "K" if by_color == WHITE else "k"
    for dr, dc in KING_DELTAS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == king:
            return True
    diagonal = ("B", "Q") if by_color == WHITE else ("b", "q")
    orthogonal = ("R", "Q") if by_color == WHITE else ("r", "q")
    for dirs, attackers in ((DIAGONALS, diagonal), (ORTHOGONALS, orthogonal)):
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                piece = board[nr][nc]
                if piece != ".":
                    if piece in attackers:
                        return True
                    break
                nr += dr
                nc += dc
    return False


def is_in_check(pos, color):
    king = find_king(pos, color)
    return king is not None and is_attacked(pos.board, king, other(color))


def castle_reason(pos, color, kingside):
    row = 7 if color == WHITE else 0
    right = ("K" if kingside else "Q") if color == WHITE else ("k" if kingside else "q")
    king = "K" if color == WHITE else "k"
    rook = "R" if color == WHITE else "r"
    if right not in pos.castling:
        return "the king or the rook has already moved"
    if pos.board[row][4] != king or pos.board[row][7 if kingside else 0] != rook:
        return "the king or the rook is not on its home square"
    empty = (5, 6) if kingside else (1, 2, 3)
    if any(pos.board[row][col] != "." for col in empty):
        return "the squares between the king and the rook are occupied"
    if is_in_check(pos, color):
        return "the king is in check"
    path = (5, 6) if kingside else (3, 2)
    if any(is_attacked(pos.board, (row, col), other(color)) for col in path):
        return "the king would pass through or land on an attacked square"
    return None


def add_pawn_move(moves, frm, to, promote):
    if promote:
        for promo in "NBRQ":
            moves.append(Move(frm, to, promo))
    else:
        moves.append(Move(frm, to))


def add_step_moves(board, moves, frm, deltas, color):
    r, c = frm
    for dr, dc in deltas:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 8 and 0 <= nc < 8:
            target = board[nr][nc]
            if target == "." or piece_color(target) != color:
                moves.append(Move(frm, (nr, nc)))


def add_sliding_moves(board, moves, frm, dirs, color):
    r, c = frm
    for dr, dc in dirs:
        nr, nc = r + dr, c + dc
        while 0 <= nr < 8 and 0 <= nc < 8:
            target = board[nr][nc]
            if target == ".":
                moves.append(Move(frm, (nr, nc)))
            else:
                if piece_color(target) != color:
                    moves.append(Move(frm, (nr, nc)))
                break
            nr += dr
            nc += dc


def pseudo_moves(pos, color):
    board = pos.board
    moves = []
    for r in range(8):
        for c in range(8):
            piece = board[r][c]
            if piece == "." or piece_color(piece) != color:
                continue
            kind = piece.upper()
            frm = (r, c)
            if kind == "P":
                step = -1 if color == WHITE else 1
                last_row = 0 if color == WHITE else 7
                home_row = 6 if color == WHITE else 1
                ahead = r + step
                if 0 <= ahead < 8 and board[ahead][c] == ".":
                    add_pawn_move(moves, frm, (ahead, c), ahead == last_row)
                    if r == home_row and board[r + 2 * step][c] == ".":
                        moves.append(Move(frm, (r + 2 * step, c)))
                for dc in (-1, 1):
                    nc = c + dc
                    if not (0 <= ahead < 8 and 0 <= nc < 8):
                        continue
                    target = board[ahead][nc]
                    if target != "." and piece_color(target) != color:
                        add_pawn_move(moves, frm, (ahead, nc), ahead == last_row)
                    elif pos.ep == (ahead, nc):
                        moves.append(Move(frm, (ahead, nc), special="ep"))
            elif kind == "N":
                add_step_moves(board, moves, frm, KNIGHT_DELTAS, color)
            elif kind == "K":
                add_step_moves(board, moves, frm, KING_DELTAS, color)
            else:
                dirs = DIAGONALS if kind == "B" else ORTHOGONALS if kind == "R" else DIAGONALS + ORTHOGONALS
                add_sliding_moves(board, moves, frm, dirs, color)
    row = 7 if color == WHITE else 0
    for kingside in (True, False):
        if castle_reason(pos, color, kingside) is None:
            col = 6 if kingside else 2
            moves.append(Move((row, 4), (row, col), special="castleK" if kingside else "castleQ"))
    return moves


def apply_move(pos, move):
    board = [list(row) for row in pos.board]
    (fr, fc), (tr, tc) = move.frm, move.to
    piece = board[fr][fc]
    color = piece_color(piece)
    kind = piece.upper()
    captured = board[tr][tc]
    board[fr][fc] = "."
    if move.special == "ep":
        board[fr][tc] = "."
        captured = "p" if color == WHITE else "P"
    elif move.special == "castleK":
        board[tr][5] = board[tr][7]
        board[tr][7] = "."
    elif move.special == "castleQ":
        board[tr][3] = board[tr][0]
        board[tr][0] = "."
    placed = piece
    if move.promo:
        placed = move.promo if color == WHITE else move.promo.lower()
    board[tr][tc] = placed
    rights = set(pos.castling)
    if kind == "K":
        rights.difference_update(("K", "Q") if color == WHITE else ("k", "q"))
    if kind == "R" and move.frm in ROOK_HOMES:
        rights.discard(ROOK_HOMES[move.frm])
    if captured in ("R", "r") and move.to in ROOK_HOMES:
        rights.discard(ROOK_HOMES[move.to])
    ep = ((fr + tr) // 2, fc) if kind == "P" and abs(tr - fr) == 2 else None
    halfmove = 0 if kind == "P" or captured != "." else pos.halfmove + 1
    fullmove = pos.fullmove + (1 if color == BLACK else 0)
    return Position(
        tuple(tuple(row) for row in board),
        other(color),
        "".join(ch for ch in "KQkq" if ch in rights),
        ep,
        halfmove,
        fullmove,
    )


def legal_moves(pos, color=None):
    color = color or pos.turn
    legal = []
    for move in pseudo_moves(pos, color):
        if not is_in_check(apply_move(pos, move), color):
            legal.append(move)
    return legal


def insufficient_material(pos):
    pieces = [pos.board[r][c] for r in range(8) for c in range(8) if pos.board[r][c] != "."]
    if any(piece.upper() in ("P", "R", "Q") for piece in pieces):
        return False
    if len(pieces) <= 3:
        return True
    if len(pieces) == 4:
        bishops = [(r, c) for r in range(8) for c in range(8) if pos.board[r][c] in ("B", "b")]
        if len(bishops) == 2:
            return len({(r + c) % 2 for r, c in bishops}) == 1
    return False


def position_status(pos, repetitions):
    color = pos.turn
    check = is_in_check(pos, color)
    check_square = find_king(pos, color) if check else None
    legal = legal_moves(pos)
    if not legal:
        if check:
            winner = "Black" if color == WHITE else "White"
            return "checkmate", [f"Checkmate - {winner} wins."], check_square
        return "stalemate", ["Stalemate - the game is a draw."], None
    if insufficient_material(pos):
        return "material", ["Draw - insufficient material."], check_square
    lines = []
    if check:
        lines.append(f"{'White' if color == WHITE else 'Black'} is in check.")
    if pos.halfmove >= 100:
        lines.append("Draw can be claimed (50-move rule).")
    if repetitions.get(position_key(pos), 0) >= 3:
        lines.append("Draw can be claimed (threefold repetition).")
    return None, lines, check_square


def describe_move(pos, move):
    if move.special == "castleK":
        return "O-O"
    if move.special == "castleQ":
        return "O-O-O"
    piece = pos.board[move.frm[0]][move.frm[1]]
    kind = piece.upper()
    capture = pos.board[move.to[0]][move.to[1]] != "." or move.special == "ep"
    text = ("" if kind == "P" else kind) + rc_to_square(move.frm)
    text += "x" if capture else "-"
    text += rc_to_square(move.to)
    if move.promo:
        text += "=" + move.promo
    return text


def resolve_move(pos, token):
    text = re.sub(r"\s+", "", token).upper()
    color = pos.turn
    if text.replace("0", "O").replace("-", "") in ("OO", "OOO"):
        kingside = text.replace("0", "O").replace("-", "") == "OO"
        reason = castle_reason(pos, color, kingside)
        if reason:
            raise MoveError(f"castling is not allowed: {reason}")
        row = 7 if color == WHITE else 0
        return Move((row, 4), (row, 6 if kingside else 2), special="castleK" if kingside else "castleQ")
    match = MOVE_RE.match(text)
    if not match:
        raise MoveError("cannot read the move (expected something like PA2-PA3)")
    letter, from_square, _, to_square, promo = match.groups()
    frm = square_to_rc(from_square)
    to = square_to_rc(to_square)
    if frm == to:
        raise MoveError("origin and destination are the same square")
    piece = pos.board[frm[0]][frm[1]]
    if piece == ".":
        raise MoveError(f"there is no piece on {from_square}")
    holder = piece_color(piece)
    if holder != color:
        side = "White" if color == WHITE else "Black"
        shade = "white" if holder == WHITE else "black"
        raise MoveError(f"{from_square} holds a {shade} piece, but it is {side}'s turn")
    kind = piece.upper()
    if letter and letter != kind:
        raise MoveError(f"{from_square} holds a {PIECE_NAMES[kind]}, not a {PIECE_NAMES[letter]}")
    home = (7, 4) if color == WHITE else (0, 4)
    if kind == "K" and frm == home and to[0] == frm[0] and to[1] in (2, 6):
        kingside = to[1] == 6
        reason = castle_reason(pos, color, kingside)
        if reason:
            raise MoveError(f"castling is not allowed: {reason}")
        return Move(frm, to, special="castleK" if kingside else "castleQ")
    last_row = 0 if color == WHITE else 7
    if kind == "P" and to[0] == last_row:
        promo = promo or "Q"
        if promo not in ("N", "B", "R", "Q"):
            raise MoveError("a pawn can only promote to a knight, bishop, rook or queen")
    elif promo:
        raise MoveError("only a pawn reaching the last rank can promote")
    candidates = [move for move in legal_moves(pos) if move.frm == frm and move.to == to]
    if promo:
        candidates = [move for move in candidates if move.promo == promo]
    if not candidates:
        if any(move.frm == frm and move.to == to for move in pseudo_moves(pos, color)):
            if kind == "K":
                raise MoveError("the king would move into check")
            if is_in_check(pos, color):
                raise MoveError("your king is in check and that move does not resolve it")
            raise MoveError("that move would leave your king in check")
        raise MoveError(f"a {PIECE_NAMES[kind]} cannot move from {from_square} to {to_square}")
    return candidates[0]


def refresh_status(game, repetitions):
    game.over_kind, game.status_lines, game.check_square = position_status(game.pos, repetitions)


def run(path):
    pos = start_position()
    repetitions = {position_key(pos): 1}
    game = Game(pos=pos)
    refresh_status(game, repetitions)
    try:
        handle = open(path, "r", encoding="utf-8-sig")
    except FileNotFoundError:
        game.notice = f"{path} not found - showing the starting position."
        return game
    except OSError as exc:
        print(f"{path}: {exc.strerror or exc}", file=sys.stderr)
        sys.exit(2)
    with handle:
        for lineno, raw in enumerate(handle, 1):
            token = raw.split("#", 1)[0].strip()
            if not token or token in RESULTS:
                continue
            token = re.sub(r"^\d+\.*\s*", "", token).strip()
            if not token:
                continue
            if game.over_kind:
                game.error = (lineno, token, f"the game is already over: {game.status_lines[0]}")
                break
            try:
                move = resolve_move(pos, token)
            except MoveError as exc:
                game.error = (lineno, token, str(exc))
                break
            mover = "White" if pos.turn == WHITE else "Black"
            desc = describe_move(pos, move)
            pos = apply_move(pos, move)
            repetitions[position_key(pos)] = repetitions.get(position_key(pos), 0) + 1
            game.pos = pos
            refresh_status(game, repetitions)
            if game.check_square:
                desc += "#" if game.over_kind == "checkmate" else "+"
            game.last_move, game.last_desc, game.last_mover = move, desc, mover
    return game


def render(pos, last_move, check_square, use_color, use_ascii):
    board = pos.board
    highlighted = set()
    if last_move is not None:
        highlighted.update((last_move.frm, last_move.to))
    border = "  +" + "+".join(["---"] * 8) + "+"
    files_line = "    " + "   ".join(FILES)

    def paint(text, codes):
        return f"\x1b[{codes}m{text}\x1b[0m" if use_color else text

    lines = [files_line, paint(border, "38;5;240")]
    for r in range(8):
        cells = []
        for c in range(8):
            piece = board[r][c]
            light = (r + c) % 2 == 0
            if (r, c) == check_square:
                bg = "48;5;197"
            elif (r, c) in highlighted:
                bg = "48;5;33"
            else:
                bg = "48;5;137" if light else "48;5;94"
            if use_ascii:
                glyph = piece
            elif use_color or piece.islower():
                glyph = GLYPHS.get(piece.upper(), " ")
            else:
                glyph = OUTLINE_GLYPHS.get(piece.upper(), " ")
            if piece == "." and not use_color:
                glyph = "·"
            if piece == "." and use_color:
                cells.append(paint("   ", bg))
            else:
                fg = "" if piece == "." else ("1;38;5;231" if piece.isupper() else "38;5;16")
                cells.append(paint(f" {glyph} ", f"{bg};{fg}" if fg else bg))
        lines.append(f"{8 - r} |" + "|".join(cells) + "|")
        lines.append(paint(border, "38;5;240"))
    lines.append(files_line)
    print("\n".join(lines))


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Render and validate a chess game stored in a moves file.",
        epilog="Moves file format: one move per line, for example PA2-PA3 (pawn from A2 to A3).",
    )
    parser.add_argument("-f", "--file", default="moves.txt", help="moves file to load (default: moves.txt)")
    parser.add_argument("--ascii", action="store_true", help="draw pieces as letters instead of Unicode symbols")
    parser.add_argument("--no-color", action="store_true", help="disable colored squares")
    parser.add_argument("--debug", action="store_true", help="explain why colours are on or off")
    return parser.parse_args(argv)


ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
PROBE_WIDTH = 16


def console_colour_support():
    """Reports whether colour codes really render on this console, with a reason otherwise."""
    if os.name != "nt":
        return True, ""
    try:
        import ctypes

        class Coord(ctypes.Structure):
            _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]

        class SmallRect(ctypes.Structure):
            _fields_ = [(name, ctypes.c_short) for name in ("Left", "Top", "Right", "Bottom")]

        class ScreenBufferInfo(ctypes.Structure):
            _fields_ = [
                ("dwSize", Coord),
                ("dwCursorPosition", Coord),
                ("wAttributes", ctypes.c_ushort),
                ("srWindow", SmallRect),
                ("dwMaximumWindowSize", Coord),
            ]

        kernel32 = ctypes.windll.kernel32
        handle_t, dword_t = ctypes.c_void_p, ctypes.c_ulong
        pointer = ctypes.POINTER
        kernel32.GetStdHandle.restype = handle_t
        kernel32.GetStdHandle.argtypes = [dword_t]
        kernel32.GetConsoleMode.argtypes = [handle_t, pointer(dword_t)]
        kernel32.SetConsoleMode.argtypes = [handle_t, dword_t]
        kernel32.GetConsoleScreenBufferInfo.argtypes = [handle_t, pointer(ScreenBufferInfo)]
        kernel32.SetConsoleCursorPosition.argtypes = [handle_t, Coord]
        kernel32.FillConsoleOutputCharacterW.argtypes = [handle_t, ctypes.c_wchar, dword_t, Coord, pointer(dword_t)]
        kernel32.FillConsoleOutputAttribute.argtypes = [handle_t, ctypes.c_ushort, dword_t, Coord, pointer(dword_t)]

        def state(handle, info):
            if not kernel32.GetConsoleScreenBufferInfo(handle, ctypes.byref(info)):
                return None
            return info.dwCursorPosition.X, info.dwCursorPosition.Y, info.wAttributes, info.dwSize.X

        handle = kernel32.GetStdHandle(-11)
        mode = dword_t()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False, "output is not a Windows console"
        if not mode.value & ENABLE_VIRTUAL_TERMINAL_PROCESSING:
            if not kernel32.SetConsoleMode(handle, mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING):
                return False, "the console refused colour mode"
        info = ScreenBufferInfo()
        before = state(handle, info)
        if before is None:
            return False, "the console state is unreadable"
        column, row, attributes, width = before
        if width - column < PROBE_WIDTH:
            return False, "no room to check colour support"
        sys.stdout.write("\x1b[1C")
        sys.stdout.flush()
        after = state(handle, info)
        works = after is not None and after[:2] == (column + 1, row)
        origin = Coord(column, row)
        if not works:
            written = dword_t()
            kernel32.FillConsoleOutputCharacterW(handle, " ", PROBE_WIDTH, origin, ctypes.byref(written))
            kernel32.FillConsoleOutputAttribute(handle, attributes, PROBE_WIDTH, origin, ctypes.byref(written))
        kernel32.SetConsoleCursorPosition(handle, origin)
        return (True, "") if works else (False, "the console ignores colour codes")
    except Exception:
        return False, "the Windows console check failed"


def console_font_supports_pieces():
    """Windows only: reports whether the console font has every chess glyph this app draws."""
    if os.name != "nt":
        return True, ""
    try:
        import ctypes

        class Coord(ctypes.Structure):
            _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]

        class ConsoleFontInfoEx(ctypes.Structure):
            _fields_ = [
                ("cbSize", ctypes.c_ulong),
                ("nFont", ctypes.c_ulong),
                ("dwFontSize", Coord),
                ("FontFamily", ctypes.c_uint),
                ("Index", ctypes.c_uint),
                ("FaceName", ctypes.c_wchar * 32),
            ]

        class LogFontW(ctypes.Structure):
            _fields_ = [
                ("lfHeight", ctypes.c_long),
                ("lfWidth", ctypes.c_long),
                ("lfEscapement", ctypes.c_long),
                ("lfOrientation", ctypes.c_long),
                ("lfWeight", ctypes.c_long),
                ("lfItalic", ctypes.c_ubyte),
                ("lfUnderline", ctypes.c_ubyte),
                ("lfStrikeOut", ctypes.c_ubyte),
                ("lfCharSet", ctypes.c_ubyte),
                ("lfOutPrecision", ctypes.c_ubyte),
                ("lfClipPrecision", ctypes.c_ubyte),
                ("lfQuality", ctypes.c_ubyte),
                ("lfPitchAndFamily", ctypes.c_ubyte),
                ("lfFaceName", ctypes.c_wchar * 32),
            ]

        kernel32 = ctypes.windll.kernel32
        gdi32 = ctypes.windll.gdi32
        handle_t, dword_t = ctypes.c_void_p, ctypes.c_ulong
        pointer = ctypes.POINTER
        kernel32.GetStdHandle.restype = handle_t
        kernel32.GetStdHandle.argtypes = [dword_t]
        kernel32.GetCurrentConsoleFontEx.restype = dword_t
        kernel32.GetCurrentConsoleFontEx.argtypes = [handle_t, ctypes.c_int, pointer(ConsoleFontInfoEx)]
        gdi32.GetDC.restype = handle_t
        gdi32.GetDC.argtypes = [handle_t]
        gdi32.CreateFontIndirectW.restype = handle_t
        gdi32.CreateFontIndirectW.argtypes = [pointer(LogFontW)]
        gdi32.SelectObject.restype = handle_t
        gdi32.SelectObject.argtypes = [handle_t, handle_t]
        gdi32.GetGlyphIndicesW.restype = dword_t
        gdi32.GetGlyphIndicesW.argtypes = [handle_t, ctypes.c_wchar_p, ctypes.c_int, pointer(ctypes.c_ushort), ctypes.c_uint]
        gdi32.DeleteObject.argtypes = [handle_t]
        gdi32.DeleteDC.argtypes = [handle_t]

        handle = kernel32.GetStdHandle(-11)
        info = ConsoleFontInfoEx()
        info.cbSize = ctypes.sizeof(ConsoleFontInfoEx)
        if not kernel32.GetCurrentConsoleFontEx(handle, 0, ctypes.byref(info)):
            return False, ""
        raw_face = ctypes.string_at(ctypes.addressof(info) + ConsoleFontInfoEx.FaceName.offset, 64)
        face = raw_face.decode("utf-16-le", "replace").split("\x00")[0].strip()
        if not face:
            return False, face
        logfont = LogFontW()
        logfont.lfHeight = -abs(info.dwFontSize.Y) or -16
        logfont.lfCharSet = 1
        ctypes.memmove(
            ctypes.addressof(logfont) + LogFontW.lfFaceName.offset,
            face.encode("utf-16-le"),
            min(len(face), 31) * 2,
        )
        dc = gdi32.GetDC(None)
        if not dc:
            return False, face
        font = gdi32.CreateFontIndirectW(ctypes.byref(logfont))
        if not font:
            gdi32.DeleteDC(dc)
            return False, face
        try:
            gdi32.SelectObject(dc, font)
            index = ctypes.c_ushort()
            for code in range(0x2654, 0x2660):
                if gdi32.GetGlyphIndicesW(dc, chr(code), 1, ctypes.byref(index), 0) == 0 or index.value == 0xFFFF:
                    return False, face
            return True, face
        finally:
            gdi32.DeleteObject(font)
            gdi32.DeleteDC(dc)
    except Exception:
        return False, ""


def main(argv=None):
    args = parse_args(argv)
    want_color = not args.no_color and "NO_COLOR" not in os.environ and sys.stdout.isatty()
    colour_ok, colour_reason = console_colour_support() if want_color else (False, "")
    use_color = want_color and colour_ok
    encoding = (sys.stdout.encoding or "").lower().replace("-", "").replace("_", "")
    use_ascii = args.ascii or "utf" not in encoding
    face = ""
    if not use_ascii and os.name == "nt" and sys.stdout.isatty():
        supports, face = console_font_supports_pieces()
        use_ascii = not supports
    if args.debug:
        reason = colour_reason or "not a terminal, or disabled by an option"
        print(f"colour: {'on' if use_color else 'off (' + reason + ')'}", file=sys.stderr)
        if args.ascii:
            pieces = "letters (--ascii)"
        elif "utf" not in encoding:
            pieces = "letters (the output stream is not UTF-8)"
        elif use_ascii:
            pieces = f"letters (the console font '{face or '?'}' has no chess glyphs)"
        elif face:
            pieces = f"symbols (font: {face})"
        else:
            pieces = "symbols"
        print(f"pieces: {pieces}", file=sys.stderr)
    game = run(args.file)
    print(f"Chess - {args.file}")
    print()
    render(game.pos, game.last_move, game.check_square, use_color, use_ascii)
    print()
    if game.over_kind:
        print(f"Game over: {game.status_lines[0]}")
    else:
        turn = "White" if game.pos.turn == WHITE else "Black"
        print(f"Move {game.pos.fullmove} - {turn} to play")
        for line in game.status_lines:
            print(line)
    if game.last_move is not None:
        print(f"Last move: {game.last_mover} {game.last_desc}")
    else:
        print("No moves played yet.")
    if game.notice:
        print(game.notice)
    if game.error:
        lineno, token, reason = game.error
        sys.stdout.flush()
        print(f"{args.file}:{lineno}: cannot apply '{token}': {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
