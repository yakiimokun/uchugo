"""Value Network 学習 CLI の契約テスト。"""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.train_value import _encode_boards, _loader, main
from src.value_network import ValueNetwork


class ValueTrainingTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.input_dir = self.folder / "sgf"
        self.input_dir.mkdir()
        self.output = self.folder / "model.pt"

    def _sgf(self, name: str, first_move: str, result="B+R"):
        (self.input_dir / name).write_text(
            f"(;GM[1]SZ[9]KM[6.5]RE[{result}];B[{first_move}];W[bb])",
            encoding="utf-8",
        )

    def _run(self, *extra: str) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        argv = [
            "--input", str(self.input_dir),
            "--board-size", "9",
            "--output", str(self.output),
            "--epochs", "1",
            "--batch-size", "2",
            "--device", "cpu",
            *extra,
        ]
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(argv)
        return status, stdout.getvalue(), stderr.getvalue()

    def test_channel_order_matches_encoder(self):
        boards = np.array([[[0, 1], [-1, 0]]], dtype=np.int8)

        encoded = _encode_boards(boards)

        self.assertEqual(encoded.shape, (1, 3, 2, 2))
        self.assertEqual(encoded.dtype, torch.float32)
        self.assertEqual(encoded[0, :, 0, 0].tolist(), [1, 0, 0])
        self.assertEqual(encoded[0, :, 0, 1].tolist(), [0, 1, 0])
        self.assertEqual(encoded[0, :, 1, 0].tolist(), [0, 0, 1])

    def test_two_games_save_loadable_state_dict(self):
        self._sgf("black.sgf", "aa", "B+R")
        self._sgf("white.sgf", "cc", "W+R")

        status, output, errors = self._run()

        self.assertEqual(status, 0, errors)
        self.assertIn("検証: 1棋譜", output)
        self.assertIn("validation loss=", output)
        self.assertTrue(self.output.is_file())
        model = ValueNetwork(9)
        model.load_state_dict(torch.load(self.output, map_location="cpu", weights_only=True))
        with torch.no_grad():
            value = model(torch.zeros(1, 3, 9, 9))
        self.assertEqual(value.shape, (1, 1))

    def test_all_symmetries_preserve_channels_and_values(self):
        """各サイズの8変換で全チャンネルと勝敗ラベルの対応を確認する。"""
        for size in (9, 13, 19):
            boards = np.zeros((3, size, size), dtype=np.int8)
            boards[:, 1, 2] = 1
            boards[:, 3, 1] = -1
            original = boards.copy()
            values = np.array([-1, 0, 1], dtype=np.float32)
            dataset = _loader(boards, values, 3, False, 42, augment=True).dataset
            for symmetry in range(8):
                with self.subTest(size=size, symmetry=symmetry):
                    expected = np.rot90(boards, symmetry % 4, axes=(-2, -1))
                    if symmetry >= 4:
                        expected = np.flip(expected, axis=-1)
                    expected = _encode_boards(expected)
                    with patch("scripts.train_value.torch.randint", return_value=torch.tensor(symmetry)):
                        for index in range(3):
                            board, target = dataset[index]
                            self.assertTrue(torch.equal(board, expected[index]))
                            self.assertEqual(board.dtype, torch.float32)
                            self.assertTrue(board.is_contiguous())
                            self.assertEqual(target.shape, (1,))
                            self.assertEqual(target.item(), values[index])
            np.testing.assert_array_equal(boards, original)

    def test_seed_reproduces_augmentation_across_epochs(self):
        """同じseedで再現でき、読み込みのたびに変換を選ぶことを確認する。"""
        boards = np.zeros((16, 9, 9), dtype=np.int8)
        boards[:, 1, 2] = 1
        values = np.arange(16, dtype=np.float32)
        left = _loader(boards, values, 16, True, 42, augment=True)
        right = _loader(boards, values, 16, True, 42, augment=True)
        epochs = []
        for _ in range(2):
            inputs, targets = next(iter(left))
            other_inputs, other_targets = next(iter(right))
            self.assertTrue(torch.equal(inputs, other_inputs))
            self.assertTrue(torch.equal(targets, other_targets))
            epochs.append(inputs[targets[:, 0].argsort()])
        self.assertFalse(torch.equal(*epochs))
        self.assertEqual(len(left.dataset), len(boards))

    def test_plain_loader_keeps_validation_boards(self):
        """既定のローダーは検証盤面を変換しない。"""
        boards = np.zeros((2, 9, 9), dtype=np.int8)
        boards[:, 1, 2] = 1
        values = np.array([-1, 1], dtype=np.float32)
        loader = _loader(boards, values, 2, False, 42)
        for _ in range(2):
            inputs, targets = next(iter(loader))
            self.assertTrue(torch.equal(inputs, _encode_boards(boards)))
            np.testing.assert_array_equal(targets.numpy().ravel(), values)

    def test_cli_augments_only_training_and_can_disable(self):
        """CLIの既定値と無効化指定が訓練ローダーだけに反映される。"""
        self._sgf("black.sgf", "aa", "B+R")
        self._sgf("white.sgf", "cc", "W+R")
        for options, enabled in (((), True), (("--no-augment",), False)):
            with self.subTest(enabled=enabled), patch(
                "scripts.train_value._loader", wraps=_loader
            ) as loader, patch("scripts.train_value._epoch", return_value=(0.5, 0.5)):
                status, output, errors = self._run(*options)
                self.assertEqual(status, 0, errors)
                training, validation = loader.call_args_list
                self.assertEqual(training.kwargs["augment"], enabled)
                self.assertNotIn("komis", training.kwargs)
                self.assertNotIn("komis", validation.kwargs)
                self.assertFalse(validation.kwargs.get("augment", False))
                self.assertIn("ランダム選択" if enabled else "訓練データ拡張: 無効", output)

    def test_one_game_needs_validation_disabled(self):
        self._sgf("only.sgf", "aa")

        status, _, errors = self._run()

        self.assertEqual(status, 1)
        self.assertIn("2 件以上", errors)
        self.assertFalse(self.output.exists())

        status, output, errors = self._run("--validation-fraction", "0")
        self.assertEqual(status, 0, errors)
        self.assertIn("検証: 0棋譜", output)
        self.assertNotIn("validation loss=", output)
        self.assertTrue(self.output.exists())

    def test_rejects_invalid_training_options(self):
        for options in (
            ("--epochs", "0"),
            ("--batch-size", "0"),
            ("--learning-rate", "0"),
            ("--validation-fraction", "1"),
        ):
            with self.subTest(options=options), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    main(list(options))
                self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
