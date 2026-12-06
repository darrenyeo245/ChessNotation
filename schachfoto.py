"""Erkennt die Figurenaufstellung auf einem zugeschnittenen Schachfoto.

Abhängigkeiten: Pillow und NumPy.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


PIECES = "PNBRQKpnbrqk"
EMPTY = "."
TILE_SIZE = 16
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def read_position(label_path):
    fields = label_path.read_text(encoding="utf-8").split()
    ranks = fields[0].split("/") if fields else []
    if len(ranks) != 8:
        raise ValueError(f"{label_path}: Erwartet werden acht FEN-Reihen.")

    squares = []
    for rank in ranks:
        expanded = []
        for symbol in rank:
            if symbol in PIECES:
                expanded.append(symbol)
            elif symbol in "12345678":
                expanded.extend(EMPTY * int(symbol))
            else:
                raise ValueError(f"{label_path}: Ungültiges FEN-Zeichen {symbol!r}.")
        if len(expanded) != 8:
            raise ValueError(f"{label_path}: Jede FEN-Reihe muss acht Felder ergeben.")
        squares.extend(expanded)
    return squares


def square_features(image_path):
    size = 8 * TILE_SIZE
    with Image.open(image_path) as source:
        board = ImageOps.exif_transpose(source).convert("RGB")
        board = board.resize((size, size), Image.Resampling.LANCZOS)
        pixels = np.asarray(board, dtype=np.float32)

    squares = pixels.reshape(8, TILE_SIZE, 8, TILE_SIZE, 3)
    squares = squares.transpose(0, 2, 1, 3, 4).reshape(64, TILE_SIZE, TILE_SIZE, 3)
    borders = np.concatenate(
        (squares[:, 0], squares[:, -1], squares[:, :, 0], squares[:, :, -1]), axis=1
    )
    background = np.median(borders, axis=1)
    return (squares - background[:, None, None, :]).reshape(64, -1)


def train(training_dir, target_photo):
    examples = []
    labels = []
    for image_path in sorted(training_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if image_path.resolve() == target_photo.resolve():
            continue
        label_path = image_path.with_suffix(".fen")
        if label_path.is_file():
            labels.extend(read_position(label_path))
            examples.extend(square_features(image_path))

    if not examples:
        raise ValueError("Kein separates Trainingsfoto mit passender .fen-Datei gefunden.")
    missing = "".join(symbol for symbol in PIECES + EMPTY if symbol not in labels)
    if missing:
        raise ValueError(f"In den Trainingsfotos fehlen Feldklassen: {missing}")
    return np.asarray(examples), labels


def encode_position(squares):
    ranks = []
    for start in range(0, 64, 8):
        rank = []
        empty_count = 0
        for symbol in squares[start : start + 8]:
            if symbol == EMPTY:
                empty_count += 1
                continue
            if empty_count:
                rank.append(str(empty_count))
                empty_count = 0
            rank.append(symbol)
        if empty_count:
            rank.append(str(empty_count))
        ranks.append("".join(rank))
    return "/".join(ranks)


def format_board(squares):
    files = "  a b c d e f g h"
    lines = [files]
    for row in range(8):
        rank = 8 - row
        lines.append(f"{rank} {' '.join(squares[row * 8 : row * 8 + 8])} {rank}")
    lines.append(files)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("foto", type=Path, help="Brettfoto, eng zugeschnitten, a8 oben links")
    parser.add_argument(
        "training", type=Path, help="Ordner mit Fotos und gleichnamigen .fen-Dateien"
    )
    args = parser.parse_args()

    try:
        examples, labels = train(args.training, args.foto)
        prediction = []
        for square in square_features(args.foto):
            distances = np.sum((examples - square) ** 2, axis=1)
            prediction.append(labels[distances.argmin()])
        print(format_board(prediction))
        print()
        print(f"FEN: {encode_position(prediction)}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Fehler: {error}\n")


if __name__ == "__main__":
    main()
