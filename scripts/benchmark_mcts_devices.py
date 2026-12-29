"""同じSGFの指定手直前でCPUとMPSのMCTSを交互に計測する。"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from main import model_path_for_size
from src.policy_gtp_engine import PolicyGTPEngine
from src.random_gtp_engine import point_to_vertex
from src.sgf_dataset import _decode_sgf, _main_sequence, _move_coordinate, _SGFParser


def _positions(path):
    trees = _SGFParser(_decode_sgf(path)).parse_collection()
    if len(trees) != 1:
        raise ValueError("単一の棋譜を指定してください")
    root = trees[0].properties
    size = int(root.get("SZ", ["19"])[0])
    komi = float(root.get("KM", ["6.5"])[0])
    moves = []
    for node in _main_sequence(trees[0]):
        if {"AB", "AW", "AE"} & node.properties.keys():
            raise ValueError("置き石や盤面編集を含む棋譜には未対応です")
        for color in ("B", "W"):
            if color in node.properties:
                point = _move_coordinate(node.properties[color][0], size)
                moves.append((color, "pass" if point is None else point_to_vertex(point, size)))
    return size, komi, moves


def _measure(engine, device, color):
    """木の構築から着手決定までを計測し、実戦の履歴は進めない。"""
    if device == "mps":
        torch.mps.synchronize()
    start = perf_counter()
    point = engine.ai.get_move(
        engine.board, 1 if color == "B" else -1, history=engine.history[:-1],
        komi=engine.komi_value, black_captures=engine.black_captures,
        white_captures=engine.white_captures,
    )
    if device == "mps":
        torch.mps.synchronize()
    return perf_counter() - start, point


def main():
    """各局面の所要秒数の中央値と着手の一致を表示する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sgf", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--moves", nargs="+", type=int, default=[13, 21, 101, 181])
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    size, komi, moves = _positions(args.sgf)
    if args.repeats < 1 or min(args.moves) < 1 or max(args.moves) > len(moves):
        parser.error("対局手数または反復回数が不正です")
    config = json.loads(args.config.read_text())
    engines = {
        device: PolicyGTPEngine(
            board_size=size, komi=komi, device=device, simulations=args.simulations,
            model_path=args.config.parent / model_path_for_size(config, size, "policy"),
            value_model_path=args.config.parent / model_path_for_size(config, size, "value"),
            c_puct=config.get("mcts_c_puct", 1.5),
        ) for device in ("cpu", "mps")
    }
    print(f"{size}路 {args.simulations}探索 × {args.repeats}回 / CPU threads={torch.get_num_threads()}")
    for device, engine in engines.items():
        _measure(engine, device, moves[0][0])
    for number, (color, vertex) in enumerate(moves, 1):
        if number in args.moves:
            times = {device: [] for device in engines}
            choices = set()
            for i in range(args.repeats):
                for device in (reversed(engines) if i % 2 else engines):
                    seconds, move = _measure(engines[device], device, color)
                    times[device].append(seconds)
                    choices.add(move)
            cpu, mps = map(median, times.values())
            print(f"{number}手目 CPU={cpu:.4f}s MPS={mps:.4f}s MPS/CPU={mps/cpu:.3f} "
                  f"着手一致={len(choices) == 1}", flush=True)
        if number == max(args.moves):
            break
        for engine in engines.values():
            if not engine.play(color, vertex):
                raise ValueError(f"{number}手目を再現できません")


if __name__ == "__main__":
    main()
