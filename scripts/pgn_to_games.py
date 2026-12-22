#!/usr/bin/env python3
"""Turn PGN files into datagen inputs.

Writes two files:

  games.txt   one game per line, "<result> <uci move> <uci move> ...", for
              `thrawn datagen rescore`. Only decided or drawn games that start
              from the standard position are kept; exact duplicates are dropped.
  book.epd    one FEN per line: each game's position after BOOK_PLIES plies,
              deduplicated, for `thrawn datagen selfplay book ...`.

Usage: pgn_to_games.py <out_dir> <file.pgn>...
Needs python-chess (`pip install chess`).
"""

import sys
from pathlib import Path

import chess
import chess.pgn

BOOK_PLIES = 16
# A game that ends inside the opening has nothing worth scoring.
MIN_PLIES = 30
RESULTS = {"1-0", "0-1", "1/2-1/2"}


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)

    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)

    games: set[str] = set()
    book: set[str] = set()
    read = skipped = 0

    for path in sys.argv[2:]:
        with open(path, encoding="utf-8", errors="replace") as handle:
            while (game := chess.pgn.read_game(handle)) is not None:
                read += 1
                result = game.headers.get("Result", "*")
                if result not in RESULTS or "FEN" in game.headers or game.errors:
                    skipped += 1
                    continue

                board = game.board()
                moves = []
                for ply, move in enumerate(game.mainline_moves(), start=1):
                    moves.append(move.uci())
                    board.push(move)
                    if ply == BOOK_PLIES:
                        book.add(board.fen())

                if len(moves) < MIN_PLIES:
                    skipped += 1
                    continue
                games.add(f"{result} {' '.join(moves)}")

    (out_dir / "games.txt").write_text("\n".join(sorted(games)) + "\n")
    (out_dir / "book.epd").write_text("\n".join(sorted(book)) + "\n")
    plies = sum(line.count(" ") for line in games)
    print(f"read {read} games, skipped {skipped}, wrote {len(games)} games "
          f"({plies} plies) and {len(book)} book positions to {out_dir}")


if __name__ == "__main__":
    main()
