"""Student agent for COMP 424 Goblet Gobblers.

Organized according to ARCHITECTURE.md:
  - Shared Constants & Move Encoding
  - Section 1: Fast Game State, Move Generation & Terminal Logic (Person 1)
  - Section 3: Heuristic Evaluation & Static Move Ordering (Person 3)
  - Section 2: Search Engine, Pruning, Time Management & StudentAgent (Person 2)
"""
from __future__ import annotations

import time
from agents.agent import Agent
import constants
from constants import (
    BOARD_SIZE,
    SMALL,
    MEDIUM,
    LARGE,
    EMPTY,
    PLAYER_1,
    PLAYER_2,
    OBSTACLE,
)
from helpers import (
    LINES,
    Move,
    top_view,
)
import numpy as np
from store import register_agent


# ============================================================================
# Shared Constants & Move Encoding (ARCHITECTURE.md Section 2)
# ============================================================================

WIN_SCORE = 100_000.0
MATE_THRESHOLD = 95_000.0
MAX_EVAL_SCORE = 9_000.0
INF_SCORE = 1_000_000.0

TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2

NUM_CELLS = 16
MOVE_SPACE = 816  # 48 placements (0..47) + 768 board moves (48..815)

_CELL_COORDS = (
    (0, 0), (0, 1), (0, 2), (0, 3),
    (1, 0), (1, 1), (1, 2), (1, 3),
    (2, 0), (2, 1), (2, 2), (2, 3),
    (3, 0), (3, 1), (3, 2), (3, 3),
)
_ZOBRIST_CACHE: dict[str, object] = {}


def move_id(move: Move) -> int:
    """Map any legal Move on a 4x4 board with 3 sizes to a unique int in [0, 815]."""
    dr, dc = move.dest
    dest_idx = (dr << 2) | dc
    if move.src is None:
        return (move.size << 4) | dest_idx
    sr, sc = move.src
    src_idx = (sr << 2) | sc
    return 48 + (move.size << 8) + (src_idx << 4) + dest_idx


def _get_zobrist_tables() -> tuple[list, list, int]:
    """Lazily build deterministic 64-bit Zobrist hash tables once per process."""
    if "tables" in _ZOBRIST_CACHE:
        return _ZOBRIST_CACHE["tables"]  # type: ignore[return-value]

    rng = np.random.default_rng(0xC0424_2026)
    mask64 = (1 << 64) - 1

    raw_board = rng.integers(1, (1 << 63) - 1, size=(16, 3, 4), dtype=np.uint64)
    z_board = [
        [[int(raw_board[cell, s, p]) & mask64 for p in range(4)] for s in range(3)]
        for cell in range(16)
    ]

    raw_res = rng.integers(1, (1 << 63) - 1, size=(3, 3, 5), dtype=np.uint64)
    z_res = [
        [[int(raw_res[p, s, cnt]) & mask64 for cnt in range(5)] for s in range(3)]
        for p in range(3)
    ]

    z_turn = int(rng.integers(1, (1 << 63) - 1, dtype=np.uint64)) & mask64
    tables = (z_board, z_res, z_turn)
    _ZOBRIST_CACHE["tables"] = tables
    return tables


def compute_zobrist(board: np.ndarray, reserves: np.ndarray, player_to_move: int) -> int:
    """Compute full 64-bit Zobrist hash from (board, reserves, player_to_move)."""
    z_board, z_res, z_turn = _get_zobrist_tables()
    h = 0
    for cell_idx, (rr, cc) in enumerate(_CELL_COORDS):
        if board[rr, cc, 0] == OBSTACLE:
            h ^= z_board[cell_idx][0][OBSTACLE]
            continue
        for s in (SMALL, MEDIUM, LARGE):
            p = int(board[rr, cc, s])
            if p != EMPTY:
                h ^= z_board[cell_idx][s][p]
    for p in (PLAYER_1, PLAYER_2):
        for s in (SMALL, MEDIUM, LARGE):
            cnt = int(reserves[p, s])
            if 0 <= cnt < 5:
                h ^= z_res[p][s][cnt]
    if player_to_move == PLAYER_2:
        h ^= z_turn
    return h


# ============================================================================
# Section 1 — Fast State, Move Generation & Terminal Logic (Person 1)
# ============================================================================

_STATE_CACHE: dict[str, object] = {}


def _get_state_tables() -> tuple[dict[int, bytes], tuple, tuple, tuple, tuple, dict[int, int]]:
    """Lazily precompute 16-bit win lookup tables and immutable Move byte-chunk tables."""
    if "tables" in _STATE_CACHE:
        return _STATE_CACHE["tables"]  # type: ignore[return-value]

    masks = np.arange(1 << NUM_CELLS, dtype=np.uint16)
    win_tables: dict[int, bytes] = {}
    for k in (3, 4):
        win_arr = np.zeros(1 << NUM_CELLS, dtype=np.uint8)
        for ln in LINES[k]:
            lm = 0
            for rr, cc in ln:
                lm |= 1 << ((rr << 2) | cc)
            win_arr |= (masks & lm) == lm
        win_tables[k] = win_arr.tobytes()

    unchecked = Move._unchecked
    bits_lo = [tuple(i for i in range(8) if (b >> i) & 1) for b in range(256)]
    bits_hi = [tuple(i + 8 for i in range(8) if (b >> i) & 1) for b in range(256)]

    place_singletons = [
        [unchecked(None, _CELL_COORDS[d], s) for d in range(NUM_CELLS)]
        for s in (SMALL, MEDIUM, LARGE)
    ]
    place_lo = tuple(
        tuple(tuple(place_singletons[s][i] for i in bits_lo[b]) for b in range(256))
        for s in (SMALL, MEDIUM, LARGE)
    )
    place_hi = tuple(
        tuple(tuple(place_singletons[s][i] for i in bits_hi[b]) for b in range(256))
        for s in (SMALL, MEDIUM, LARGE)
    )

    bmove_singletons = [
        [
            [
                unchecked(_CELL_COORDS[src], _CELL_COORDS[dst], s) if dst != src else None
                for dst in range(NUM_CELLS)
            ]
            for src in range(NUM_CELLS)
        ]
        for s in (SMALL, MEDIUM, LARGE)
    ]
    bmove_lo = tuple(
        tuple(
            tuple(
                tuple(bmove_singletons[s][src][i] for i in bits_lo[b] if i != src)  # type: ignore[misc]
                for b in range(256)
            )
            for src in range(NUM_CELLS)
        )
        for s in (SMALL, MEDIUM, LARGE)
    )
    bmove_hi = tuple(
        tuple(
            tuple(
                tuple(bmove_singletons[s][src][i] for i in bits_hi[b] if i != src)  # type: ignore[misc]
                for b in range(256)
            )
            for src in range(NUM_CELLS)
        )
        for s in (SMALL, MEDIUM, LARGE)
    )

    bit_to_idx = {1 << i: i for i in range(NUM_CELLS)}
    tables = (win_tables, place_lo, place_hi, bmove_lo, bmove_hi, bit_to_idx)
    _STATE_CACHE["tables"] = tables
    return tables


class GameState:
    """In-place mutable game state with O(1) apply/undo, bitboard terminal checks, and incremental Zobrist."""

    __slots__ = (
        "board",
        "reserves",
        "owners",
        "sizes",
        "obstacle",
        "obstacle_idx",
        "live_lines",
        "_live_line_cells",
        "_live_line_masks",
        "_cell_line_counts",
        "_b_mv",
        "_r_mv",
        "_o_mv",
        "_s_mv",
        "_stk",
        "_res",
        "_own",
        "_sz",
        "p1_top_mask",
        "p2_top_mask",
        "_fit0",
        "_fit1",
        "_fit2",
        "_z_board",
        "_z_res",
        "_z_turn",
        "_win_tables",
        "_place_lo",
        "_place_hi",
        "_bmove_lo",
        "_bmove_hi",
        "_bit_to_idx",
        "player_to_move",
        "ply",
        "zobrist",
    )

    def __init__(
        self,
        board: np.ndarray,
        reserves: np.ndarray,
        owners: np.ndarray,
        sizes: np.ndarray,
        obstacle: tuple[int, int],
        live_lines: tuple[tuple[tuple[int, int], ...], ...],
        live_line_cells: tuple[tuple[int, ...], ...],
        live_line_masks: tuple[int, ...],
        cell_line_counts: tuple[int, ...],
        player_to_move: int,
        ply: int,
        zobrist: int,
    ) -> None:
        self.board = board
        self.reserves = reserves
        self.owners = owners
        self.sizes = sizes
        self.obstacle = obstacle
        self.obstacle_idx = ((obstacle[0] << 2) | obstacle[1]) if obstacle[0] >= 0 else -1
        self.live_lines = live_lines
        self._live_line_cells = live_line_cells
        self._live_line_masks = live_line_masks
        self._cell_line_counts = cell_line_counts

        # Zero-copy 1D memoryviews mutate underlying C-contiguous NumPy arrays without subscript tuple allocs
        self._b_mv = memoryview(board.ravel())
        self._r_mv = memoryview(reserves.ravel())
        self._o_mv = memoryview(owners.ravel())
        self._s_mv = memoryview(sizes.ravel())

        # Pure-Python int mirrors for fast reads in hot move-gen/apply/eval loops
        self._stk = list(self._b_mv)
        self._res = list(self._r_mv)
        self._own = list(self._o_mv)
        self._sz = list(self._s_mv)

        p1_mask = 0
        p2_mask = 0
        f0 = 0
        f1 = 0
        f2 = 0
        for idx in range(NUM_CELLS):
            ow = self._own[idx]
            if ow == OBSTACLE:
                continue
            bit = 1 << idx
            if ow == PLAYER_1:
                p1_mask |= bit
            elif ow == PLAYER_2:
                p2_mask |= bit
            top_s = self._sz[idx]
            if top_s < SMALL:
                f0 |= bit
                f1 |= bit
                f2 |= bit
            elif top_s < MEDIUM:
                f1 |= bit
                f2 |= bit
            elif top_s < LARGE:
                f2 |= bit

        self.p1_top_mask = p1_mask
        self.p2_top_mask = p2_mask
        self._fit0 = f0
        self._fit1 = f1
        self._fit2 = f2

        z_board, z_res, z_turn = _get_zobrist_tables()
        self._z_board = z_board
        self._z_res = z_res
        self._z_turn = z_turn

        win_tables, place_lo, place_hi, bmove_lo, bmove_hi, bit_to_idx = _get_state_tables()
        self._win_tables = win_tables
        self._place_lo = place_lo
        self._place_hi = place_hi
        self._bmove_lo = bmove_lo
        self._bmove_hi = bmove_hi
        self._bit_to_idx = bit_to_idx

        self.player_to_move = player_to_move
        self.ply = ply
        self.zobrist = zobrist

    @classmethod
    def from_position(
        cls,
        board: np.ndarray,
        reserves: np.ndarray,
        player_to_move: int,
        ply: int = 0,
    ) -> "GameState":
        """Build once at the start of step() from the referee's board and reserves arrays."""
        b = np.array(board, dtype=np.int8, copy=True, order="C")
        r = np.array(reserves, dtype=np.int8, copy=True, order="C")
        owners, sizes = top_view(b)

        obs = (-1, -1)
        for rr in range(BOARD_SIZE):
            for cc in range(BOARD_SIZE):
                if b[rr, cc, 0] == OBSTACLE:
                    obs = (rr, cc)
                    break
            if obs[0] != -1:
                break

        win_len = int(constants.WIN_LENGTH)
        all_lines = LINES[win_len]
        live_lines = tuple(
            ln for ln in all_lines if all(b[rr, cc, 0] != OBSTACLE for rr, cc in ln)
        )
        live_line_cells = tuple(
            tuple((rr << 2) | cc for rr, cc in ln) for ln in live_lines
        )
        live_line_masks = tuple(
            sum(1 << idx for idx in ln_cells) for ln_cells in live_line_cells
        )

        counts = [0] * NUM_CELLS
        for ln_cells in live_line_cells:
            for idx in ln_cells:
                counts[idx] += 1

        h = compute_zobrist(b, r, player_to_move)
        return cls(
            board=b,
            reserves=r,
            owners=owners,
            sizes=sizes,
            obstacle=obs,
            live_lines=live_lines,
            live_line_cells=live_line_cells,
            live_line_masks=live_line_masks,
            cell_line_counts=tuple(counts),
            player_to_move=player_to_move,
            ply=ply,
            zobrist=h,
        )

    def get_legal_moves(self) -> list[Move]:
        """Return all legal moves for `self.player_to_move` in deterministic helpers.get_valid_moves order."""
        p = self.player_to_move
        res = self._res
        r_base = p * 3
        f0 = self._fit0
        f1 = self._fit1
        f2 = self._fit2
        place_lo = self._place_lo
        place_hi = self._place_hi

        moves: list[Move] = []
        extend = moves.extend

        if res[r_base] > 0 and f0:
            extend(place_lo[SMALL][f0 & 0xFF])
            extend(place_hi[SMALL][f0 >> 8])
        if res[r_base + 1] > 0 and f1:
            extend(place_lo[MEDIUM][f1 & 0xFF])
            extend(place_hi[MEDIUM][f1 >> 8])
        if res[r_base + 2] > 0 and f2:
            extend(place_lo[LARGE][f2 & 0xFF])
            extend(place_hi[LARGE][f2 >> 8])

        if not constants.ALLOW_MOVES:
            return moves

        pm = self.p1_top_mask if p == PLAYER_1 else self.p2_top_mask
        if not pm:
            return moves

        sz = self._sz
        fits = (f0, f1, f2)
        bmove_lo = self._bmove_lo
        bmove_hi = self._bmove_hi
        bit_to_idx = self._bit_to_idx

        while pm:
            lsb = pm & -pm
            pm ^= lsb
            src_idx = bit_to_idx[lsb]
            s = sz[src_idx]
            dm = fits[s] & ~lsb
            if dm:
                extend(bmove_lo[s][src_idx][dm & 0xFF])
                extend(bmove_hi[s][src_idx][dm >> 8])

        return moves

    def has_any_legal_move(self, player: int | None = None) -> bool:
        """Fast O(1) bitboard check for whether `player` has at least one legal move."""
        p = self.player_to_move if player is None else player
        res = self._res
        r_base = p * 3
        if (
            (res[r_base + 2] > 0 and self._fit2)
            or (res[r_base + 1] > 0 and self._fit1)
            or (res[r_base] > 0 and self._fit0)
        ):
            return True

        if not constants.ALLOW_MOVES:
            return False

        pm = self.p1_top_mask if p == PLAYER_1 else self.p2_top_mask
        if not pm:
            return False

        sz = self._sz
        fits = (self._fit0, self._fit1, self._fit2)
        bit_to_idx = self._bit_to_idx
        while pm:
            lsb = pm & -pm
            pm ^= lsb
            if fits[sz[bit_to_idx[lsb]]] & ~lsb:
                return True
        return False

    def apply_move(self, move: Move) -> tuple[int, int, int, int, int, int, int, int]:
        """Apply a legal `move` for `self.player_to_move` in place and return an O(1) undo token."""
        p = self.player_to_move
        dr, dc = move.dest
        d_idx = (dr << 2) | dc
        d_bit = 1 << d_idx
        not_d_bit = ~d_bit
        s = move.size

        prev_zobrist = self.zobrist
        prev_dest_owner = self._own[d_idx]
        prev_dest_size = self._sz[d_idx]
        p1_mask = self.p1_top_mask
        p2_mask = self.p2_top_mask
        f0 = self._fit0
        f1 = self._fit1
        f2 = self._fit2

        undo_token = (prev_zobrist, prev_dest_owner, prev_dest_size, p1_mask, p2_mask, f0, f1, f2)
        h = prev_zobrist

        if move.src is None:
            r_idx = p * 3 + s
            prev_cnt = self._res[r_idx]
            new_cnt = prev_cnt - 1
            self._res[r_idx] = new_cnt
            self._r_mv[r_idx] = new_cnt
            z_res_ps = self._z_res[p][s]
            if 0 <= prev_cnt < 5:
                h ^= z_res_ps[prev_cnt]
            if 0 <= new_cnt < 5:
                h ^= z_res_ps[new_cnt]
        else:
            sr, sc = move.src
            s_idx = (sr << 2) | sc
            s_bit = 1 << s_idx
            sb_base = s_idx * 3
            stk = self._stk
            stk[sb_base + s] = EMPTY
            self._b_mv[sb_base + s] = EMPTY
            h ^= self._z_board[s_idx][s][p]

            under_owner = EMPTY
            under_size = -1
            if s == LARGE:
                m_own = stk[sb_base + MEDIUM]
                if m_own != EMPTY:
                    under_owner = m_own
                    under_size = MEDIUM
                else:
                    sm_own = stk[sb_base + SMALL]
                    if sm_own != EMPTY:
                        under_owner = sm_own
                        under_size = SMALL
            elif s == MEDIUM:
                sm_own = stk[sb_base + SMALL]
                if sm_own != EMPTY:
                    under_owner = sm_own
                    under_size = SMALL

            self._own[s_idx] = under_owner
            self._sz[s_idx] = under_size
            self._o_mv[s_idx] = under_owner
            self._s_mv[s_idx] = under_size

            if under_owner != p:
                not_s_bit = ~s_bit
                if p == PLAYER_1:
                    p1_mask &= not_s_bit
                    if under_owner == PLAYER_2:
                        p2_mask |= s_bit
                else:
                    p2_mask &= not_s_bit
                    if under_owner == PLAYER_1:
                        p1_mask |= s_bit

            if under_size == -1:
                f0 |= s_bit
                f1 |= s_bit
                f2 |= s_bit
            elif under_size == SMALL:
                f1 |= s_bit
                f2 |= s_bit
            else:
                f2 |= s_bit

        db_idx = d_idx * 3 + s
        self._stk[db_idx] = p
        self._b_mv[db_idx] = p
        self._own[d_idx] = p
        self._sz[d_idx] = s
        self._o_mv[d_idx] = p
        self._s_mv[d_idx] = s

        if p == PLAYER_1:
            p1_mask |= d_bit
            p2_mask &= not_d_bit
        else:
            p2_mask |= d_bit
            p1_mask &= not_d_bit

        if s == SMALL:
            f0 &= not_d_bit
        elif s == MEDIUM:
            f0 &= not_d_bit
            f1 &= not_d_bit
        else:
            f0 &= not_d_bit
            f1 &= not_d_bit
            f2 &= not_d_bit

        self.p1_top_mask = p1_mask
        self.p2_top_mask = p2_mask
        self._fit0 = f0
        self._fit1 = f1
        self._fit2 = f2
        self.zobrist = h ^ self._z_board[d_idx][s][p] ^ self._z_turn
        self.ply += 1
        self.player_to_move = 3 - p
        return undo_token

    def undo_move(self, move: Move, undo_token: tuple) -> None:
        """Restore exact state prior to `apply_move(move)` in O(1) with zero array allocations."""
        (
            self.zobrist,
            prev_dest_owner,
            prev_dest_size,
            self.p1_top_mask,
            self.p2_top_mask,
            self._fit0,
            self._fit1,
            self._fit2,
        ) = undo_token
        mover = 3 - self.player_to_move
        dr, dc = move.dest
        d_idx = (dr << 2) | dc
        s = move.size
        db_idx = d_idx * 3 + s

        self._stk[db_idx] = EMPTY
        self._b_mv[db_idx] = EMPTY
        self._own[d_idx] = prev_dest_owner
        self._sz[d_idx] = prev_dest_size
        self._o_mv[d_idx] = prev_dest_owner
        self._s_mv[d_idx] = prev_dest_size

        if move.src is None:
            r_idx = mover * 3 + s
            cnt = self._res[r_idx] + 1
            self._res[r_idx] = cnt
            self._r_mv[r_idx] = cnt
        else:
            sr, sc = move.src
            s_idx = (sr << 2) | sc
            sb_idx = s_idx * 3 + s
            self._stk[sb_idx] = mover
            self._b_mv[sb_idx] = mover
            self._own[s_idx] = mover
            self._sz[s_idx] = s
            self._o_mv[s_idx] = mover
            self._s_mv[s_idx] = s

        self.ply -= 1
        self.player_to_move = mover

    def apply_pass(self) -> int:
        """Pass turn in place when ALLOW_MOVES is False and current player has no legal placements."""
        prev_z = self.zobrist
        self.zobrist = prev_z ^ self._z_turn
        self.ply += 1
        self.player_to_move = 3 - self.player_to_move
        return prev_z

    def undo_pass(self, prev_z: int) -> None:
        """Undo `apply_pass` in O(1)."""
        self.zobrist = prev_z
        self.ply -= 1
        self.player_to_move = 3 - self.player_to_move

    def check_winner_after_last_move(self) -> int:
        """Check if the move JUST played by `3 - self.player_to_move` ended the game.
        Enforces the Uncovering Rule: `self.player_to_move` (opponent of last_mover) is checked FIRST."""
        win_tbl = self._win_tables[int(constants.WIN_LENGTH)]
        if self.player_to_move == PLAYER_1:
            if win_tbl[self.p1_top_mask]:
                return PLAYER_1
            if win_tbl[self.p2_top_mask]:
                return PLAYER_2
        else:
            if win_tbl[self.p2_top_mask]:
                return PLAYER_2
            if win_tbl[self.p1_top_mask]:
                return PLAYER_1
        return 0

    def check_terminal(self, legal_moves: list[Move] | None = None) -> tuple[bool, int, str]:
        """Evaluate terminal status right before `self.player_to_move` acts at `self.ply`."""
        w = self.check_winner_after_last_move()
        if w != 0:
            return (True, w, "revealed" if w == self.player_to_move else "line")
        if self.ply >= constants.MAX_PLIES:
            return (True, 0, "ply_cap")

        has_moves = (
            bool(legal_moves)
            if legal_moves is not None
            else self.has_any_legal_move(self.player_to_move)
        )
        if constants.ALLOW_MOVES:
            if not has_moves:
                return (True, 3 - self.player_to_move, "no_moves")
            return (False, 0, "")

        if not has_moves and not self.has_any_legal_move(3 - self.player_to_move):
            return (True, 0, "exhausted")
        return (False, 0, "")


# ============================================================================
# Section 3 — Heuristic Evaluation & Static Move Ordering (Person 3)
# ============================================================================

# Piece solidity inside lines (S, M, L), top-piece board values, and reserve values
SIZE_F = (0.55, 0.80, 1.00)
SIZE_W = (15.4, 30.0, 53.4)
INTERSECTION_W = (2.5, 5.0, 9.0)
RES_W = (8.0, 20.0, 42.0)
LAST_LARGE_RESERVE_BONUS = 13.3

# Open-line base weights indexed by win_length -> piece count in line
_OPEN_LINE_W = {
    3: (0.0, 18.0, 165.0, 1000.0),
    4: (0.0, 9.4, 54.0, 195.0, 1000.0),
}

# Tactical horizon threat weights (calibrated to SearchEngine ASPIRATION_DELTA=140 & contempt=5/35)
THREAT_WIN = 2_800.0
THREAT_ONE = 95.0
THREAT_DEFENSIBLE_FORK = 360.0
THREAT_UNBLOCKABLE_ONE = 1_500.0
THREAT_DOUBLE = 1_900.0

# Static move-ordering weights (strictly within [-5_000, +5_000] per ARCHITECTURE.md Section 3.2)
_ORDER_SIZE_BASE = (12.0, 28.0, 50.0)
_ORDER_INTER_BASE = (6.0, 10.0, 15.0)


def _uncovered_piece(stk: list[int], src_idx: int, top_size: int) -> tuple[int, int]:
    """Return (owner, size) of the piece directly beneath `top_size` at `src_idx`."""
    if top_size == SMALL:
        return EMPTY, -1
    sb = src_idx * 3
    if top_size == LARGE:
        m_own = stk[sb + MEDIUM]
        if m_own != EMPTY:
            return m_own, MEDIUM
    s_own = stk[sb + SMALL]
    if s_own != EMPTY:
        return s_own, SMALL
    return EMPTY, -1


def _can_complete_line(
    state: GameState,
    side: int,
    target_idx: int,
    line_mask: int,
    win_tbl: bytes,
) -> bool:
    """Return True in O(1) if `side` has a legal, uncover-safe move onto `target_idx` completing `line_mask`."""
    t_sz = state._sz[target_idx]
    if t_sz >= LARGE:
        return False

    res = state._res
    r_base = side * 3
    if res[r_base + LARGE] > 0:
        return True
    if t_sz < MEDIUM and res[r_base + MEDIUM] > 0:
        return True
    if t_sz < SMALL and res[r_base + SMALL] > 0:
        return True

    if not constants.ALLOW_MOVES:
        return False

    opp = 3 - side
    pm = state.p1_top_mask if side == PLAYER_1 else state.p2_top_mask
    opp_mask = state.p2_top_mask if side == PLAYER_1 else state.p1_top_mask
    opp_after_cover = opp_mask & ~(1 << target_idx)
    sz = state._sz
    stk = state._stk
    bit_to_idx = state._bit_to_idx

    while pm:
        lsb = pm & -pm
        pm ^= lsb
        src_idx = bit_to_idx[lsb]
        s = sz[src_idx]
        if s <= t_sz:
            continue
        u_own = EMPTY
        if s == LARGE:
            sb = src_idx * 3
            u_own = stk[sb + MEDIUM]
            if u_own == EMPTY:
                u_own = stk[sb + SMALL]
        elif s == MEDIUM:
            u_own = stk[src_idx * 3 + SMALL]

        if (lsb & line_mask) and u_own != side:
            continue
        if u_own == opp and win_tbl[opp_after_cover | lsb]:
            continue
        return True
    return False


def evaluate(state: GameState, perspective_player: int) -> float:
    """Goblet-aware static evaluation of a non-terminal state from `perspective_player`'s viewpoint."""
    stm = state.player_to_move
    k = int(constants.WIN_LENGTH)
    win_tbl = state._win_tables[k]
    line_w = _OPEN_LINE_W[k]

    own = state._own
    sz = state._sz
    stk = state._stk
    res = state._res
    cell_lines = state._cell_line_counts
    p1_mask = state.p1_top_mask
    p2_mask = state.p2_top_mask
    not_large_mask = state._fit2

    # 1. Reserve flexibility balance + retention bonus for keeping >=1 LARGE in reserve
    p1_res_l = res[3 + LARGE]
    p2_res_l = res[6 + LARGE]
    p1_max_avail = LARGE if p1_res_l > 0 else (MEDIUM if res[3 + MEDIUM] > 0 else (SMALL if res[3] > 0 else -1))
    p2_max_avail = LARGE if p2_res_l > 0 else (MEDIUM if res[6 + MEDIUM] > 0 else (SMALL if res[6] > 0 else -1))

    score_p1 = (
        RES_W[SMALL] * (res[3 + SMALL] - res[6 + SMALL])
        + RES_W[MEDIUM] * (res[3 + MEDIUM] - res[6 + MEDIUM])
        + RES_W[LARGE] * (p1_res_l - p2_res_l)
        + (LAST_LARGE_RESERVE_BONUS if p1_res_l > 0 else 0.0)
        - (LAST_LARGE_RESERVE_BONUS if p2_res_l > 0 else 0.0)
    )

    # 2. Top-piece control, live-line intersections, and buried-stack suppression
    occ = p1_mask | p2_mask
    bit_to_idx = state._bit_to_idx
    allow_mvs = constants.ALLOW_MOVES
    while occ:
        lsb = occ & -occ
        occ ^= lsb
        idx = bit_to_idx[lsb]
        ow = own[idx]
        top_s = sz[idx]
        if allow_mvs:
            if ow == PLAYER_1 and top_s > p1_max_avail:
                p1_max_avail = top_s
            elif ow == PLAYER_2 and top_s > p2_max_avail:
                p2_max_avail = top_s

        val = SIZE_W[top_s] + cell_lines[idx] * INTERSECTION_W[top_s]
        if top_s >= MEDIUM:
            sb = idx * 3
            if top_s == LARGE:
                m_own = stk[sb + MEDIUM]
                if m_own != EMPTY:
                    val += 16.0 if m_own != ow else -5.0
                else:
                    s_own = stk[sb + SMALL]
                    if s_own != EMPTY:
                        val += 8.0 if s_own != ow else -5.0
            else:
                s_own = stk[sb + SMALL]
                if s_own != EMPTY:
                    val += 6.0 if s_own != ow else -5.0

        if ow == PLAYER_1:
            score_p1 += val
        else:
            score_p1 -= val

    # 3. Live-line potential (distinguishing un-gobbleable LARGE locks from gobbleable S/M blockers)
    #    plus exact 1-ply uncover-safe threat candidates
    stm_has_win = False
    opp_win_mask = 0
    opp_shared_threat_cells = 0xFFFF
    opp_threat_lines = 0

    live_cells = state._live_line_cells
    live_masks = state._live_line_masks
    opp_top_mask = p2_mask if stm == PLAYER_1 else p1_mask

    for ln_i in range(len(live_masks)):
        ln_mask = live_masks[ln_i]
        p1_in = p1_mask & ln_mask
        p2_in = p2_mask & ln_mask
        if not (p1_in | p2_in):
            continue

        ln = live_cells[ln_i]
        p1_cnt = 0
        p2_cnt = 0
        p1_sol = 0.0
        p2_sol = 0.0
        p1_max_s = -1
        p2_max_s = -1
        non_p1_idx = -1
        non_p2_idx = -1

        for c_idx in ln:
            ow = own[c_idx]
            if ow == PLAYER_1:
                p1_cnt += 1
                cs = sz[c_idx]
                p1_sol += SIZE_F[cs]
                if cs > p1_max_s:
                    p1_max_s = cs
                non_p2_idx = c_idx
            elif ow == PLAYER_2:
                p2_cnt += 1
                cs = sz[c_idx]
                p2_sol += SIZE_F[cs]
                if cs > p2_max_s:
                    p2_max_s = cs
                non_p1_idx = c_idx
            else:
                non_p1_idx = c_idx
                non_p2_idx = c_idx

        # P1 offensive potential on this line
        if p1_cnt > 0:
            avg_sol = p1_sol / p1_cnt
            if p2_cnt == 0:
                score_p1 += line_w[p1_cnt] * avg_sol
            elif p2_cnt == 1 and p2_max_s < LARGE and p1_max_avail > p2_max_s:
                if p1_cnt == k - 1:
                    score_p1 += (0.60 * line_w[p1_cnt]) * avg_sol
                elif p1_cnt == k - 2 and k == 4:
                    score_p1 += (0.50 * line_w[p1_cnt]) * avg_sol

        # P2 offensive potential on this line
        if p2_cnt > 0:
            avg_sol = p2_sol / p2_cnt
            if p1_cnt == 0:
                score_p1 -= line_w[p2_cnt] * avg_sol
            elif p1_cnt == 1 and p1_max_s < LARGE and p2_max_avail > p1_max_s:
                if p2_cnt == k - 1:
                    score_p1 -= (0.60 * line_w[p2_cnt]) * avg_sol
                elif p2_cnt == k - 2 and k == 4:
                    score_p1 -= (0.50 * line_w[p2_cnt]) * avg_sol

        # Pin penalty: top piece covering an opponent piece on a line where opponent already has k-1 pieces
        if p2_cnt == k - 1 and own[non_p2_idx] == PLAYER_1 and sz[non_p2_idx] >= MEDIUM:
            u_own, _ = _uncovered_piece(stk, non_p2_idx, sz[non_p2_idx])
            if u_own == PLAYER_2:
                score_p1 -= 16.0
        if p1_cnt == k - 1 and own[non_p1_idx] == PLAYER_2 and sz[non_p1_idx] >= MEDIUM:
            u_own, _ = _uncovered_piece(stk, non_p1_idx, sz[non_p1_idx])
            if u_own == PLAYER_1:
                score_p1 += 16.0

        # Exact 1-ply win / threat checks relative to side to move
        if stm == PLAYER_1:
            if not stm_has_win and p1_cnt == k - 1:
                if _can_complete_line(state, PLAYER_1, non_p1_idx, ln_mask, win_tbl):
                    stm_has_win = True
            if p2_cnt == k - 1:
                t_bit = 1 << non_p2_idx
                if _can_complete_line(state, PLAYER_2, non_p2_idx, ln_mask, win_tbl):
                    opp_win_mask |= t_bit
                    opp_shared_threat_cells &= opp_top_mask & ln_mask
                    opp_threat_lines += 1
        else:
            if not stm_has_win and p2_cnt == k - 1:
                if _can_complete_line(state, PLAYER_2, non_p2_idx, ln_mask, win_tbl):
                    stm_has_win = True
            if p1_cnt == k - 1:
                t_bit = 1 << non_p1_idx
                if _can_complete_line(state, PLAYER_1, non_p1_idx, ln_mask, win_tbl):
                    opp_win_mask |= t_bit
                    opp_shared_threat_cells &= opp_top_mask & ln_mask
                    opp_threat_lines += 1

    # 4. Side-to-move tactical threat score
    stm_score = score_p1 if stm == PLAYER_1 else -score_p1
    if stm_has_win:
        stm_score += THREAT_WIN
    elif opp_win_mask:
        n_threats = opp_win_mask.bit_count()
        if n_threats >= 2:
            can_defend_fork = False
            if opp_threat_lines >= 2 and opp_shared_threat_cells:
                inter_lsb = opp_shared_threat_cells & -opp_shared_threat_cells
                inter_idx = bit_to_idx[inter_lsb]
                if _can_complete_line(state, stm, inter_idx, 0, win_tbl):
                    can_defend_fork = True
            stm_score -= THREAT_DEFENSIBLE_FORK if can_defend_fork else THREAT_DOUBLE
        else:
            # Check if opponent's single threat is an unblockable all-LARGE lockout (stm lacks any LARGE)
            stm_max_avail = p1_max_avail if stm == PLAYER_1 else p2_max_avail
            opp_res_l = p2_res_l if stm == PLAYER_1 else p1_res_l
            opp_large_outside = (opp_top_mask & ~not_large_mask) & ~opp_shared_threat_cells
            if (
                stm_max_avail < LARGE
                and (opp_shared_threat_cells & not_large_mask) == 0
                and (opp_res_l > 0 or (allow_mvs and opp_large_outside != 0))
            ):
                stm_score -= THREAT_UNBLOCKABLE_ONE
            else:
                stm_score -= THREAT_ONE

    if perspective_player != stm:
        stm_score = -stm_score
    if stm_score > MAX_EVAL_SCORE:
        return MAX_EVAL_SCORE
    if stm_score < -MAX_EVAL_SCORE:
        return -MAX_EVAL_SCORE
    return stm_score


def score_moves_static(state: GameState, moves: list[Move]) -> list[float]:
    """Fast bitwise Goblet-aware static move ordering strictly bounded within [-5_000, +5_000]."""
    stm = state.player_to_move
    other = 3 - stm
    k = int(constants.WIN_LENGTH)
    win_tbl = state._win_tables[k]

    own = state._own
    sz = state._sz
    stk = state._stk
    cell_lines = state._cell_line_counts
    live_masks = state._live_line_masks

    my_mask = state.p1_top_mask if stm == PLAYER_1 else state.p2_top_mask
    opp_mask = state.p2_top_mask if stm == PLAYER_1 else state.p1_top_mask
    not_large_mask = state._fit2

    my_win_bits = 0
    win_masks_at_dest: dict[int, int] | None = None
    opp_block_bits = 0
    opp_double_block_bits = 0
    opp_gob_bits = 0
    opp_double_gob_bits = 0
    adv2_bits = 0
    adv1_bits = 0

    for ln_mask in live_masks:
        my_in = my_mask & ln_mask
        opp_in = opp_mask & ln_mask
        if not (my_in | opp_in):
            continue
        mc = my_in.bit_count()
        oc = opp_in.bit_count()

        if mc == k - 1:
            rem_bit = (ln_mask ^ my_in) & not_large_mask
            if rem_bit:
                my_win_bits |= rem_bit
                if win_masks_at_dest is None:
                    win_masks_at_dest = {rem_bit: ln_mask}
                elif rem_bit in win_masks_at_dest:
                    win_masks_at_dest[rem_bit] &= ln_mask
                else:
                    win_masks_at_dest[rem_bit] = ln_mask
        elif mc > 0 and oc <= 1 and not (opp_in & ~not_large_mask):
            open_targets = (ln_mask ^ my_in) & not_large_mask
            if mc == k - 2:
                adv2_bits |= open_targets
            else:
                adv1_bits |= open_targets

        if oc == k - 1:
            rem_bit = (ln_mask ^ opp_in) & not_large_mask
            if rem_bit:
                opp_double_block_bits |= opp_block_bits & rem_bit
                opp_block_bits |= rem_bit
                g_bits = opp_in & not_large_mask
                opp_double_gob_bits |= opp_gob_bits & g_bits
                opp_gob_bits |= g_bits

    scores: list[float] = []
    append = scores.append

    for m in moves:
        dest = m.dest
        d_idx = (dest[0] << 2) | dest[1]
        d_bit = 1 << d_idx
        s = m.size

        pri = _ORDER_SIZE_BASE[s] + cell_lines[d_idx] * _ORDER_INTER_BASE[s]
        if d_bit & adv2_bits:
            pri += 150.0
        elif d_bit & adv1_bits:
            pri += 45.0

        d_own = own[d_idx]
        if d_own == other:
            pri += 260.0 + 110.0 * sz[d_idx] - 20.0 * s
        elif d_own == stm:
            pri -= 65.0

        if d_bit & (opp_block_bits | opp_gob_bits):
            if d_bit & opp_block_bits:
                size_lock = 650.0 if s == LARGE else (140.0 if s == MEDIUM else 0.0)
                pri += (4_400.0 if (d_bit & opp_double_block_bits) else 2_200.0) + size_lock
            if d_bit & opp_gob_bits:
                pri += 4_200.0 if (d_bit & opp_double_gob_bits) else 2_100.0

        msrc = m.src
        if msrc is None:
            if d_bit & my_win_bits:
                pri += 4_800.0 - 30.0 * s
        else:
            s_idx = (msrc[0] << 2) | msrc[1]
            s_bit = 1 << s_idx
            pri -= 10.0 + cell_lines[s_idx] * 8.0

            u_own = EMPTY
            u_sz = -1
            if s == LARGE:
                sb = s_idx * 3
                m_own = stk[sb + MEDIUM]
                if m_own != EMPTY:
                    u_own = m_own
                    u_sz = MEDIUM
                else:
                    s_own = stk[sb + SMALL]
                    if s_own != EMPTY:
                        u_own = s_own
                        u_sz = SMALL
            elif s == MEDIUM:
                s_own = stk[s_idx * 3 + SMALL]
                if s_own != EMPTY:
                    u_own = s_own
                    u_sz = SMALL

            if u_own == other and win_tbl[(opp_mask & ~d_bit) | s_bit]:
                pri = -5_000.0
            else:
                if u_own == other:
                    pri -= 650.0 + 250.0 * (u_sz + 1)
                elif u_own == stm:
                    pri += 35.0

                if (d_bit & my_win_bits) and win_masks_at_dest is not None:
                    w_mask = win_masks_at_dest[d_bit]
                    if not (s_bit & w_mask) or u_own == stm:
                        pri += 4_800.0 - 30.0 * s

        if pri > 5_000.0:
            pri = 5_000.0
        elif pri < -5_000.0:
            pri = -5_000.0
        append(pri)

    return scores


# ============================================================================
# Section 2 — Search Engine, Pruning, Time Management & StudentAgent (Person 2)
# ============================================================================


def _is_tt_move_legal(state: GameState, move: Move) -> bool:
    """Fast O(1) legality check for a TT move using GameState pure-Python mirrors."""
    p = state.player_to_move
    dest = move.dest
    d_idx = (dest[0] << 2) | dest[1]
    s = move.size
    if state._own[d_idx] == OBSTACLE or state._sz[d_idx] >= s:
        return False
    msrc = move.src
    if msrc is None:
        return state._res[p * 3 + s] >= 1
    if not constants.ALLOW_MOVES or msrc == dest:
        return False
    s_idx = (msrc[0] << 2) | msrc[1]
    return state._own[s_idx] == p and state._sz[s_idx] == s


def _move_uncovers_piece(state: GameState, move: Move) -> bool:
    """Return True in O(1) if lifting `move.src` exposes a covered piece underneath."""
    msrc = move.src
    s = move.size
    if msrc is None or s == SMALL:
        return False
    sb = ((msrc[0] << 2) | msrc[1]) * 3
    stk = state._stk
    if s == LARGE:
        return stk[sb + MEDIUM] != EMPTY or stk[sb + SMALL] != EMPTY
    return stk[sb + SMALL] != EMPTY


def _generate_large_recaptures(state: GameState, target_dest: tuple[int, int]) -> list[Move]:
    """Generate all legal LARGE moves onto `target_dest` in O(1) via bitmasks."""
    d_idx = (target_dest[0] << 2) | target_dest[1]
    if not (state._fit2 & (1 << d_idx)):
        return []
    p = state.player_to_move
    recaps: list[Move] = []
    unchecked = Move._unchecked
    if state._res[p * 3 + LARGE] >= 1:
        recaps.append(unchecked(None, target_dest, LARGE))
    if constants.ALLOW_MOVES:
        pm_large = (state.p1_top_mask if p == PLAYER_1 else state.p2_top_mask) & ~state._fit2
        bit_to_idx = state._bit_to_idx
        while pm_large:
            lsb = pm_large & -pm_large
            pm_large ^= lsb
            recaps.append(unchecked(_CELL_COORDS[bit_to_idx[lsb]], target_dest, LARGE))
    return recaps


def _player_has_immediate_win(state: GameState, side: int) -> bool:
    """Return True in O(1) if `side` has an exact legal, uncover-safe 1-ply winning move."""
    k = int(constants.WIN_LENGTH)
    side_mask = state.p1_top_mask if side == PLAYER_1 else state.p2_top_mask
    if side_mask.bit_count() < k - 1:
        return False
    not_large = state._fit2
    win_tbl = state._win_tables[k]
    bit_to_idx = state._bit_to_idx
    for ln_mask in state._live_line_masks:
        side_in = side_mask & ln_mask
        if side_in.bit_count() == k - 1:
            rem_bit = (ln_mask ^ side_in) & not_large
            if rem_bit and _can_complete_line(state, side, bit_to_idx[rem_bit], ln_mask, win_tbl):
                return True
    return False


class SearchTimeout(Exception):
    """Raised internally when the step wall-clock budget is exhausted."""


class TimeManager:
    """Manages soft (next-iteration) and hard (mid-search abort) wall-clock budgets."""

    __slots__ = ("start_time", "hard_limit", "soft_limit", "hard_deadline", "soft_deadline")

    def __init__(self, start_time: float, step_limit: float, ply: int) -> None:
        self.start_time = start_time
        safety = min(0.32, step_limit * 0.16)
        hard_budget = max(0.04, step_limit - safety)

        phase_scale = 0.85 if ply < 2 else 1.0
        self.hard_limit = hard_budget
        self.soft_limit = hard_budget * 0.42 * phase_scale
        self.hard_deadline = start_time + self.hard_limit
        self.soft_deadline = start_time + self.soft_limit

    def elapsed(self) -> float:
        return time.perf_counter() - self.start_time

    def can_start_next_depth(self) -> bool:
        return time.perf_counter() < self.soft_deadline

    def check_hard_deadline(self) -> None:
        if time.perf_counter() >= self.hard_deadline:
            raise SearchTimeout


class TranspositionTable:
    """Fixed-capacity Zobrist transposition table (262,144 slots, <35 MB RSS) with multi-turn aging."""

    __slots__ = ("size", "mask", "keys", "depths", "scores", "flags", "moves", "ages", "age", "hits")

    def __init__(self, power: int = 18) -> None:
        self.size = 1 << power
        self.mask = self.size - 1
        self.keys = [0] * self.size
        self.depths = [-1] * self.size
        self.scores = [0.0] * self.size
        self.flags = [TT_EXACT] * self.size
        self.moves: list[Move | None] = [None] * self.size
        self.ages = [0] * self.size
        self.age = 0
        self.hits = 0

    def new_search(self) -> None:
        self.age = (self.age + 1) & 0xFFFF
        self.hits = 0

    def probe(self, zobrist: int) -> tuple[int, float, int, Move | None] | None:
        idx = zobrist & self.mask
        if self.keys[idx] == zobrist and self.depths[idx] >= 0:
            self.hits += 1
            return (self.depths[idx], self.scores[idx], self.flags[idx], self.moves[idx])
        return None

    def store(self, zobrist: int, depth: int, score: float, flag: int, best_move: Move | None) -> None:
        idx = zobrist & self.mask
        existing_key = self.keys[idx]
        age_diff = (self.age - self.ages[idx]) & 0xFFFF
        # Protect deep PV entries from the immediately preceding turn against shallow leaf overwrites
        if (
            existing_key == 0
            or existing_key == zobrist
            or age_diff >= 2
            or depth + (1 if age_diff == 1 else 0) >= self.depths[idx]
        ):
            if existing_key == zobrist and best_move is None:
                best_move = self.moves[idx]
            self.keys[idx] = zobrist
            self.depths[idx] = depth
            self.scores[idx] = score
            self.flags[idx] = flag
            self.moves[idx] = best_move
            self.ages[idx] = self.age


def _to_tt_score(score: float, root_dist: int) -> float:
    if score >= MATE_THRESHOLD:
        return score + root_dist
    if score <= -MATE_THRESHOLD:
        return score - root_dist
    return score


def _from_tt_score(score: float, root_dist: int) -> float:
    if score >= MATE_THRESHOLD:
        return score - root_dist
    if score <= -MATE_THRESHOLD:
        return score + root_dist
    return score


def _tt_key(state: GameState) -> int:
    """Include the game ply because the same position can have a different value near the ply cap."""
    ply_salt = (state.ply * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    return state.zobrist ^ ply_salt


class SearchEngine:
    """Iterative Deepening PVS Alpha-Beta engine with Staged TT, LMR, O(1) Win-in-1, and Quiescence."""

    NULL_WIN_EPS = 0.05
    ASPIRATION_DELTA = 140.0
    MAX_PLY_DEPTH = 64

    def __init__(
        self,
        tt: TranspositionTable,
        *,
        use_lmr: bool = True,
        use_quiescence: bool = True,
        use_staged_tt: bool = True,
        use_extensions: bool = True,
    ) -> None:
        self.tt = tt
        self.use_lmr = use_lmr
        self.use_quiescence = use_quiescence
        self.use_staged_tt = use_staged_tt
        self.use_extensions = use_extensions
        self.killers: list[list[Move | None]] = [[None, None] for _ in range(self.MAX_PLY_DEPTH + 4)]
        self.history: list[list[int]] = [[0] * MOVE_SPACE for _ in range(3)]
        self.nodes = 0
        self.beta_cutoffs = 0
        self.first_move_cutoffs = 0
        self.tt_cutoffs = 0
        self.lmr_reductions = 0
        self.win_short_circuits = 0
        self.selective_depth = 0
        self.contempt = 0.0
        self.timer: TimeManager | None = None
        self.path_hashes: set[int] = set()
        self.game_history: dict[int, int] = {}
        self._partial_root_best: tuple[Move, float] | None = None

    def _decay_tables(self) -> None:
        for p in (PLAYER_1, PLAYER_2):
            row = self.history[p]
            for i in range(MOVE_SPACE):
                row[i] >>= 2
        for k in self.killers:
            k[0] = None
            k[1] = None

    def _record_killer_and_history(
        self,
        player: int,
        move: Move,
        was_gobble: bool,
        depth: int,
        root_dist: int,
    ) -> None:
        if not was_gobble and root_dist < len(self.killers):
            slot = self.killers[root_dist]
            if slot[0] != move:
                slot[1] = slot[0]
                slot[0] = move
        mid = move_id(move)
        bonus = depth * depth
        val = self.history[player][mid] + bonus
        self.history[player][mid] = val if val < 500_000 else 500_000

    def _order_moves(
        self,
        state: GameState,
        moves: list[Move],
        tt_move: Move | None,
        root_dist: int,
    ) -> list[Move]:
        if len(moves) <= 1:
            return moves

        static_scores = score_moves_static(state, moves)
        hist_row = self.history[state.player_to_move]
        k0 = self.killers[root_dist][0] if root_dist < len(self.killers) else None
        k1 = self.killers[root_dist][1] if root_dist < len(self.killers) else None

        scored: list[tuple[float, int, Move]] = []
        append = scored.append
        for idx, mv in enumerate(moves):
            if tt_move is not None and mv == tt_move:
                pri = 10_000_000.0
            else:
                dest = mv.dest
                d_idx = (dest[0] << 2) | dest[1]
                msrc = mv.src
                if msrc is None:
                    mid = (mv.size << 4) | d_idx
                else:
                    mid = 48 + (mv.size << 8) + (((msrc[0] << 2) | msrc[1]) << 4) + d_idx
                pri = static_scores[idx] + (hist_row[mid] * 0.02)
                if k0 is not None and mv == k0:
                    pri += 45_000.0
                elif k1 is not None and mv == k1:
                    pri += 35_000.0
            append((pri, -idx, mv))

        scored.sort(reverse=True)
        return [item[2] for item in scored]

    def search(
        self,
        state: GameState,
        timer: TimeManager,
        game_history: dict[int, int],
    ) -> tuple[Move, dict]:
        self.timer = timer
        self.game_history = game_history
        self.tt.new_search()
        self._decay_tables()

        self.nodes = 0
        self.beta_cutoffs = 0
        self.first_move_cutoffs = 0
        self.tt_cutoffs = 0
        self.lmr_reductions = 0
        self.win_short_circuits = 0
        self.selective_depth = 0

        root_player = state.player_to_move
        root_opponent = 3 - root_player
        all_moves = state.get_legal_moves()
        fallback_move = all_moves[0]

        if len(all_moves) == 1:
            return fallback_move, self._make_telemetry(state.ply, 1, 0.0, timer.elapsed())

        # 1. Root 1-ply tactical pre-pass: play immediate win, prune immediate uncover self-losses
        safe_moves: list[Move] = []
        for mv in all_moves:
            tok = state.apply_move(mv)
            self.nodes += 1
            try:
                w = state.check_winner_after_last_move()
            finally:
                state.undo_move(mv, tok)
            if w == root_player:
                return mv, self._make_telemetry(state.ply, 1, WIN_SCORE - 1.0, timer.elapsed())
            if w != root_opponent:
                safe_moves.append(mv)

        candidate_moves = safe_moves if safe_moves else all_moves
        best_move = candidate_moves[0]
        if len(candidate_moves) == 1:
            return best_move, self._make_telemetry(state.ply, 1, 0.0, timer.elapsed())

        # Anti-repetition contempt derived from root static evaluation
        root_eval = round(evaluate(state, root_player), 1)
        if root_eval > 60.0:
            self.contempt = 35.0
        elif root_eval < -60.0:
            self.contempt = -35.0
        else:
            self.contempt = 5.0

        tt_entry = self.tt.probe(_tt_key(state))
        root_tt_move = tt_entry[3] if tt_entry is not None else None
        ordered_root = self._order_moves(state, candidate_moves, root_tt_move, 0)
        best_move = ordered_root[0]
        best_score = root_eval
        completed_depth = 0

        max_depth = min(self.MAX_PLY_DEPTH, max(1, constants.MAX_PLIES - state.ply))
        self.path_hashes = {state.zobrist}

        for depth in range(1, max_depth + 1):
            if depth > 1 and not timer.can_start_next_depth():
                break

            self._partial_root_best = None
            try:
                if depth >= 3 and abs(best_score) < MATE_THRESHOLD:
                    alpha = best_score - self.ASPIRATION_DELTA
                    beta = best_score + self.ASPIRATION_DELTA
                    iter_move, iter_score = self._search_root(state, ordered_root, depth, alpha, beta)
                    if iter_score <= alpha:
                        self._partial_root_best = None
                        iter_move, iter_score = self._search_root(state, ordered_root, depth, -INF_SCORE, beta)
                    elif iter_score >= beta:
                        iter_move, iter_score = self._search_root(state, ordered_root, depth, alpha, INF_SCORE)
                else:
                    iter_move, iter_score = self._search_root(state, ordered_root, depth, -INF_SCORE, INF_SCORE)

                best_move = iter_move
                best_score = iter_score
                completed_depth = depth

                ordered_root = [best_move] + [m for m in ordered_root if m != best_move]

                if abs(best_score) >= MATE_THRESHOLD:
                    break

            except SearchTimeout:
                if self._partial_root_best is not None:
                    best_move, best_score = self._partial_root_best
                break

        return best_move, self._make_telemetry(state.ply, completed_depth, best_score, timer.elapsed())

    def _search_root(
        self,
        state: GameState,
        root_moves: list[Move],
        depth: int,
        alpha: float,
        beta: float,
    ) -> tuple[Move, float]:
        assert self.timer is not None
        alpha_orig = alpha
        best_move = root_moves[0]
        best_score = -INF_SCORE
        mover = state.player_to_move
        own = state._own

        for idx, mv in enumerate(root_moves):
            self.timer.check_hard_deadline()
            dest = mv.dest
            d_idx = (dest[0] << 2) | dest[1]
            dest_own = own[d_idx]
            was_gobble = dest_own != EMPTY
            gobble_opp_medium = (dest_own == 3 - mover and mv.size == MEDIUM)
            q_target = dest if gobble_opp_medium else None
            next_depth = depth - 1

            tok = state.apply_move(mv)
            self.nodes += 1
            child_z = state.zobrist
            try:
                if child_z in self.path_hashes:
                    if _player_has_immediate_win(state, state.player_to_move):
                        score = -(WIN_SCORE - 2)
                    else:
                        score = -self.contempt
                else:
                    is_past_rep = self.game_history.get(child_z, 0) >= 1
                    rep_pen = 30.0 if (is_past_rep and self.contempt > 0.0) else 0.0
                    eff_alpha = alpha + rep_pen
                    eff_beta = beta + rep_pen
                    self.path_hashes.add(child_z)
                    try:
                        if idx == 0 or eff_alpha >= eff_beta:
                            raw_score = -self._negamax(state, next_depth, -eff_beta, -eff_alpha, 1, q_target)
                        else:
                            raw_score = -self._negamax(
                                state, next_depth, -eff_alpha - self.NULL_WIN_EPS, -eff_alpha, 1, q_target
                            )
                            if raw_score > eff_alpha and raw_score < eff_beta:
                                raw_score = -self._negamax(state, next_depth, -eff_beta, -eff_alpha, 1, q_target)
                        score = raw_score - rep_pen if (rep_pen and abs(raw_score) < MATE_THRESHOLD) else raw_score
                    finally:
                        self.path_hashes.discard(child_z)
            finally:
                state.undo_move(mv, tok)

            if score > best_score:
                best_score = score
                best_move = mv
            if score > alpha:
                alpha = score
            if best_score > alpha_orig and best_score < beta:
                self._partial_root_best = (best_move, best_score)
            if alpha >= beta:
                self.beta_cutoffs += 1
                if idx == 0:
                    self.first_move_cutoffs += 1
                self._record_killer_and_history(mover, mv, was_gobble, depth, 0)
                break

        flag = TT_EXACT
        if best_score <= alpha_orig:
            flag = TT_UPPER
        elif best_score >= beta:
            flag = TT_LOWER
        self.tt.store(_tt_key(state), depth, _to_tt_score(best_score, 0), flag, best_move)
        return best_move, best_score

    def _quiesce_recapture(
        self,
        state: GameState,
        alpha: float,
        beta: float,
        root_dist: int,
        recapture_dest: tuple[int, int],
    ) -> float:
        """1-ply tactical recapture check when the horizon move gobbled a piece with MEDIUM."""
        stand_pat = round(evaluate(state, state.player_to_move), 1)
        if stand_pat >= beta:
            return stand_pat
        if stand_pat > alpha:
            alpha = stand_pat

        recaps = _generate_large_recaptures(state, recapture_dest)
        if not recaps:
            return stand_pat

        best = stand_pat
        for mv in recaps:
            tok = state.apply_move(mv)
            self.nodes += 1
            try:
                if root_dist + 1 > self.selective_depth:
                    self.selective_depth = root_dist + 1
                w = state.check_winner_after_last_move()
                if w != 0:
                    sc = -(WIN_SCORE - (root_dist + 1)) if w == state.player_to_move else (WIN_SCORE - (root_dist + 1))
                elif state.ply >= constants.MAX_PLIES:
                    sc = 0.0
                elif self.use_extensions and _player_has_immediate_win(state, state.player_to_move):
                    if root_dist + 2 > self.selective_depth:
                        self.selective_depth = root_dist + 2
                    sc = -(WIN_SCORE - (root_dist + 2))
                else:
                    sc = -round(evaluate(state, state.player_to_move), 1)
            finally:
                state.undo_move(mv, tok)

            if sc > best:
                best = sc
            if sc > alpha:
                alpha = sc
            if alpha >= beta:
                break
        return best

    def _search_child(
        self,
        state: GameState,
        mv: Move,
        dest_own: int,
        move_idx: int,
        depth: int,
        alpha: float,
        beta: float,
        root_dist: int,
        node_contempt: float,
        can_reduce: bool,
    ) -> tuple[float, bool]:
        mover = state.player_to_move
        gobble_opp_medium = (dest_own == 3 - mover and mv.size == MEDIUM)
        q_target = mv.dest if gobble_opp_medium else None
        next_depth = depth - 1

        tok = state.apply_move(mv)
        self.nodes += 1
        child_z = state.zobrist
        try:
            if child_z in self.path_hashes:
                if _player_has_immediate_win(state, state.player_to_move):
                    return -(WIN_SCORE - (root_dist + 2)), False
                return -node_contempt, True

            self.path_hashes.add(child_z)
            try:
                if move_idx == 0:
                    score = -self._negamax(state, next_depth, -beta, -alpha, root_dist + 1, q_target)
                else:
                    if can_reduce:
                        self.lmr_reductions += 1
                        score = -self._negamax(
                            state, depth - 2, -alpha - self.NULL_WIN_EPS, -alpha, root_dist + 1, None
                        )
                        if score > alpha:
                            score = -self._negamax(
                                state, next_depth, -alpha - self.NULL_WIN_EPS, -alpha, root_dist + 1, q_target
                            )
                            if score > alpha and score < beta:
                                score = -self._negamax(
                                    state, next_depth, -beta, -alpha, root_dist + 1, q_target
                                )
                    else:
                        score = -self._negamax(
                            state, next_depth, -alpha - self.NULL_WIN_EPS, -alpha, root_dist + 1, q_target
                        )
                        if score > alpha and score < beta:
                            score = -self._negamax(
                                state, next_depth, -beta, -alpha, root_dist + 1, q_target
                            )
                return score, False
            finally:
                self.path_hashes.discard(child_z)
        finally:
            state.undo_move(mv, tok)

    def _negamax(
        self,
        state: GameState,
        depth: int,
        alpha: float,
        beta: float,
        root_dist: int,
        recapture_target: tuple[int, int] | None = None,
    ) -> float:
        if (self.nodes & 63) == 0 and self.timer is not None:
            self.timer.check_hard_deadline()

        if root_dist > self.selective_depth:
            self.selective_depth = root_dist

        # 1. Terminal line & ply-cap checks before transposition lookup or move generation
        winner = state.check_winner_after_last_move()
        if winner != 0:
            if winner == state.player_to_move:
                return WIN_SCORE - root_dist
            return -WIN_SCORE + root_dist

        if state.ply >= constants.MAX_PLIES:
            return 0.0

        max_possible = WIN_SCORE - (root_dist + 1)
        if beta > max_possible:
            beta = max_possible
            if alpha >= beta:
                return beta

        # Exact O(1) 1-ply win short-circuit (exact for depth >= 1; +1 ply mate horizon at leaves)
        if (depth >= 1 or self.use_extensions) and _player_has_immediate_win(state, state.player_to_move):
            self.win_short_circuits += 1
            if root_dist + 1 > self.selective_depth:
                self.selective_depth = root_dist + 1
            return max_possible

        # 2. Transposition Table probe
        alpha_orig = alpha
        tt_key = _tt_key(state)
        tt_entry = self.tt.probe(tt_key)
        tt_move: Move | None = None
        if tt_entry is not None:
            tt_depth, raw_tt_score, tt_flag, tt_move = tt_entry
            if tt_depth >= depth:
                tt_score = _from_tt_score(raw_tt_score, root_dist)
                if tt_flag == TT_EXACT:
                    return tt_score
                if tt_flag == TT_LOWER and tt_score > alpha:
                    alpha = tt_score
                elif tt_flag == TT_UPPER and tt_score < beta:
                    beta = tt_score
                if alpha >= beta:
                    return tt_score

        # 3. Leaf evaluation (skip redundant check_terminal when ALLOW_MOVES is True)
        if depth <= 0:
            if not constants.ALLOW_MOVES:
                is_over, term_winner, _ = state.check_terminal()
                if is_over:
                    if term_winner == 0:
                        return 0.0
                    return WIN_SCORE - root_dist if term_winner == state.player_to_move else -WIN_SCORE + root_dist
            if self.use_quiescence and recapture_target is not None:
                return self._quiesce_recapture(state, alpha, beta, root_dist, recapture_target)
            return round(evaluate(state, state.player_to_move), 1)

        mover = state.player_to_move
        own = state._own
        node_contempt = self.contempt if (root_dist & 1) == 0 else -self.contempt
        best_score = -INF_SCORE
        best_move: Move | None = None
        used_cycle_score = False
        next_move_idx = 0

        # 4. Stage 1: Try TT move BEFORE generating & sorting all ~75 legal moves!
        if self.use_staged_tt and tt_move is not None and _is_tt_move_legal(state, tt_move):
            dest = tt_move.dest
            d_idx = (dest[0] << 2) | dest[1]
            dest_own = own[d_idx]
            was_gobble = dest_own != EMPTY
            score, cycle_hit = self._search_child(
                state, tt_move, dest_own, 0, depth, alpha, beta, root_dist, node_contempt, False
            )
            best_score = score
            best_move = tt_move
            used_cycle_score = cycle_hit
            next_move_idx = 1
            if score > alpha:
                alpha = score
            if alpha >= beta:
                self.beta_cutoffs += 1
                self.first_move_cutoffs += 1
                self.tt_cutoffs += 1
                self._record_killer_and_history(mover, tt_move, was_gobble, depth, root_dist)
                if not used_cycle_score:
                    self.tt.store(tt_key, depth, _to_tt_score(best_score, root_dist), TT_LOWER, best_move)
                return best_score

        # 5. Stage 2: Generate & order remaining legal moves
        moves = state.get_legal_moves()
        if not moves:
            is_over, term_winner, _ = state.check_terminal(moves)
            if is_over:
                if term_winner == 0:
                    return 0.0
                return WIN_SCORE - root_dist if term_winner == state.player_to_move else -WIN_SCORE + root_dist

            # Forced pass when ALLOW_MOVES is False and opponent still has placements
            prev_z = state.apply_pass()
            self.nodes += 1
            try:
                return -self._negamax(state, depth - 1, -beta, -alpha, root_dist + 1, None)
            finally:
                state.undo_pass(prev_z)

        if next_move_idx == 1 and tt_move is not None:
            remaining = [m for m in moves if m != tt_move]
            ordered = self._order_moves(state, remaining, None, root_dist)
        else:
            ordered = self._order_moves(state, moves, tt_move, root_dist)
            if best_move is None:
                best_move = ordered[0]

        k0 = self.killers[root_dist][0] if root_dist < len(self.killers) else None
        k1 = self.killers[root_dist][1] if root_dist < len(self.killers) else None

        for offset, mv in enumerate(ordered):
            move_idx = next_move_idx + offset
            dest = mv.dest
            d_idx = (dest[0] << 2) | dest[1]
            dest_own = own[d_idx]
            was_gobble = dest_own != EMPTY
            can_reduce = (
                self.use_lmr
                and depth >= 3
                and move_idx >= 4
                and not was_gobble
                and mv != k0
                and mv != k1
                and not _move_uncovers_piece(state, mv)
            )

            score, cycle_hit = self._search_child(
                state, mv, dest_own, move_idx, depth, alpha, beta, root_dist, node_contempt, can_reduce
            )

            if score > best_score:
                best_score = score
                best_move = mv
                used_cycle_score = cycle_hit
            if score > alpha:
                alpha = score
            if alpha >= beta:
                self.beta_cutoffs += 1
                if move_idx == 0:
                    self.first_move_cutoffs += 1
                self._record_killer_and_history(mover, mv, was_gobble, depth, root_dist)
                break

        if not used_cycle_score:
            flag = TT_EXACT
            if best_score <= alpha_orig:
                flag = TT_UPPER
            elif best_score >= beta:
                flag = TT_LOWER
            self.tt.store(tt_key, depth, _to_tt_score(best_score, root_dist), flag, best_move)

        return best_score

    def _make_telemetry(self, ply: int, completed_depth: int, root_score: float, elapsed_s: float) -> dict:
        return {
            "ply": ply,
            "completed_depth": completed_depth,
            "selective_depth": max(completed_depth, self.selective_depth),
            "nodes": self.nodes,
            "nps": round(self.nodes / elapsed_s, 1) if elapsed_s > 1e-6 else 0.0,
            "tt_hits": self.tt.hits,
            "tt_cutoffs": self.tt_cutoffs,
            "lmr_reductions": self.lmr_reductions,
            "win_short_circuits": self.win_short_circuits,
            "beta_cutoffs": self.beta_cutoffs,
            "first_move_cutoffs": self.first_move_cutoffs,
            "root_score": round(root_score, 2),
            "elapsed_s": round(elapsed_s, 4),
        }


@register_agent("student_agent")
class StudentAgent(Agent):
    """Iterative-deepening PVS Alpha-Beta agent with Staged Zobrist TT, LMR, and strict time control."""

    def __init__(self) -> None:
        super().__init__()
        self.name = "StudentAgent"
        _get_zobrist_tables()
        _get_state_tables()
        self.turn_count = 0
        self.tt = TranspositionTable(power=18)
        self.engine = SearchEngine(self.tt)
        self.game_history: dict[int, int] = {}
        self.last_search_info: dict = {}

    def _infer_ply(self, board: np.ndarray, player: int) -> int:
        base_ply = 2 * self.turn_count + (player - 1)
        if constants.ALLOW_MOVES:
            return base_ply
        placed = int(np.count_nonzero((board == PLAYER_1) | (board == PLAYER_2)))
        return max(base_ply, placed)

    def step(self, board: np.ndarray, reserves: np.ndarray, player: int, opponent: int) -> Move:
        start = time.perf_counter()
        ply = self._infer_ply(board, player)
        timer = TimeManager(start, float(constants.STEP_TIME_LIMIT), ply)

        state = GameState.from_position(board, reserves, player, ply=ply)
        self.game_history[state.zobrist] = self.game_history.get(state.zobrist, 0) + 1

        chosen_move, telemetry = self.engine.search(state, timer, self.game_history)

        tok = state.apply_move(chosen_move)
        self.game_history[state.zobrist] = self.game_history.get(state.zobrist, 0) + 1
        state.undo_move(chosen_move, tok)

        self.turn_count += 1
        self.last_search_info = telemetry
        return chosen_move
