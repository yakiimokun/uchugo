"""コミのSGF読み込みから学習・GTP推論までを検証する。"""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from scripts.train_value import _encode_boards
from src.board_encoder import encode_board
from src.policy_gtp_engine import PolicyGTPEngine
from src.rules import BLACK, WHITE
from src.sgf_dataset import SGFError, samples_from_sgf
from src.value_network import ValueNetwork
from src.value_training_data import load_value_splits


class ValueKomiTest(unittest.TestCase):
    """コミが学習と推論の入力に混ざらないことを確認する。"""

    def test_training_and_inference_agree(self):
        """各盤面サイズと手番で学習と推論の3面が一致する。"""
        for size in (9, 13, 19):
            board = np.zeros((size, size), dtype=np.int8)
            board[0, 1] = BLACK
            board[1, 0] = WHITE
            for color in (BLACK, WHITE):
                trained = _encode_boards(board[None] * color)[0]
                torch.testing.assert_close(trained, encode_board(board.tolist(), color))

    def test_sgf_komi_does_not_change_inputs(self):
        """コミの有無や値が違ってもパスを含む同一棋譜の入力は一致する。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for i, prop in enumerate(("", "KM[6.5]", "KM[-2.5]")):
                (root / f"{i}.sgf").write_text(f"(;SZ[9]{prop}RE[B+R];B[aa];W[];B[bb])")
            split = load_value_splits(root, 9, 0)
            inputs = _encode_boards(split.train_boards)
            self.assertEqual(inputs.shape, (9, 3, 9, 9))
            torch.testing.assert_close(inputs[:3], inputs[3:6])
            torch.testing.assert_close(inputs[:3], inputs[6:])

    def test_missing_and_invalid_komi_are_reported(self):
        """KM省略を許可し、不正な値は報告する。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'valid.sgf').write_text('(;SZ[9]KM[0]RE[B+R];B[])')
            for i, prop in enumerate(('', 'KM[nan]', 'KM[inf]', 'KM[abc]', 'KM[]')):
                path = root / f'bad{i}.sgf'
                path.write_text(f'(;SZ[9]{prop}RE[B+R];B[])')
                with self.assertRaises(SGFError):
                    samples_from_sgf(path, require_komi=True)
            # PolicyはKM省略の棋譜も引き続き読み込める。
            self.assertEqual(samples_from_sgf(root / 'bad0.sgf')[0], 9)
            split = load_value_splits(root, 9, 0)
            self.assertCountEqual(split.train_files, ('bad0.sgf', 'valid.sgf'))
            self.assertEqual(len(split.skipped_files), 4)
            self.assertTrue(all('KM' in item['reason'] for item in split.skipped_files))

    def test_four_channel_weights_are_rejected(self):
        """コミ面を含む重みを誤って読み込まない。"""
        state = ValueNetwork(9).state_dict()
        state['conv.0.weight'] = torch.zeros(64, 4, 3, 3)
        with tempfile.NamedTemporaryFile(suffix='.pt') as checkpoint:
            torch.save(state, checkpoint.name)
            with self.assertRaisesRegex(ValueError, 'cannot load value model'):
                PolicyGTPEngine(board_size=9, model=_Policy(9), value_model_path=checkpoint.name)

    def test_gtp_komi_does_not_change_inputs(self):
        """GTPのコミ変更が両モデルの入力に影響しないことを確認する。"""
        for size in (9, 13, 19):
            policy = _Policy(size)
            value = _RecordingValue(size)
            engine = PolicyGTPEngine(board_size=size, model=policy, value_model=value)
            for color in ("b", "w"):
                for komi in (6.5, -2.5, 0.0):
                    engine.clear_board()
                    self.assertTrue(engine.komi(komi))
                    self.assertIsNotNone(engine.genmove(color))
                    if komi == 6.5:
                        baseline = policy.inputs, value.inputs
                    for inputs, expected in zip((policy.inputs, value.inputs), baseline):
                        self.assertEqual(inputs.shape[1], 3)
                        torch.testing.assert_close(inputs, expected)
            self.assertFalse(engine.komi(float('nan')))
            self.assertEqual(engine.komi_value, 0.0)


class _Policy(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.board_size = size

    def forward(self, inputs):
        self.inputs = inputs.clone()
        return torch.zeros(len(inputs), self.board_size**2 + 1)


class _RecordingValue(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.board_size = size
        self.inputs = None

    def forward(self, inputs):
        self.inputs = inputs.clone()
        return torch.zeros(len(inputs), 1)


class ExistingSplitKomiTest(unittest.TestCase):
    """固定検証割り当てを保持した不正なコミの除外を検証する。"""

    def test_existing_validation_with_invalid_komi_is_excluded_without_reassignment(self):
        """除外対象の予約とハッシュを維持し、残る検証棋譜を使う。"""
        import hashlib
        import json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            texts = {
                'train.sgf': '(;SZ[9]KM[6.5]RE[B+R];B[aa])',
                'valid.sgf': '(;SZ[9]KM[6.5]RE[W+R];W[bb])',
                'invalid_komi.sgf': '(;SZ[9]KM[abc]RE[B+R];B[cc])',
            }
            for name, text in texts.items():
                (root / name).write_text(text)
            manifest = {
                'version': 1, 'board_size': 9, 'train_files': ['train.sgf'],
                'validation_files': [
                    {'file': name, 'sha256': hashlib.sha256((root / name).read_bytes()).hexdigest()}
                    for name in ('valid.sgf', 'invalid_komi.sgf')
                ],
            }
            path = root / 'split_9x9.json'
            path.write_text(json.dumps(manifest))
            split = load_value_splits(root, 9)
            self.assertEqual(split.train_files, ('train.sgf',))
            self.assertEqual(split.validation_files, ('valid.sgf',))
            self.assertEqual(split.skipped_files[0]['file'], 'invalid_komi.sgf')
            self.assertIn('KM', split.skipped_files[0]['reason'])
            self.assertEqual(json.loads(path.read_text()), manifest)
            # 同じファイル名でも内容が変わっていれば除外を口実に許可しない。
            (root / 'invalid_komi.sgf').write_text(texts['invalid_komi.sgf'] + '\n')
            with self.assertRaisesRegex(ValueError, '内容が変更'):
                load_value_splits(root, 9)
            (root / 'invalid_komi.sgf').unlink()
            with self.assertRaisesRegex(ValueError, '検証棋譜がない'):
                load_value_splits(root, 9)

    def test_all_validation_excluded_is_error_and_manifest_is_unchanged(self):
        """検証0件でも訓練棋譜を検証へ回さず停止する。"""
        import hashlib
        import json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('train1', 'train2', 'valid'):
                km = 'KM[abc]' if name == 'valid' else 'KM[6.5]'
                (root / f'{name}.sgf').write_text(f'(;SZ[9]{km}RE[B+R];B[])')
            manifest = {'version': 1, 'board_size': 9, 'train_files': ['train1.sgf', 'train2.sgf'],
                        'validation_files': [{'file': 'valid.sgf', 'sha256': hashlib.sha256((root / 'valid.sgf').read_bytes()).hexdigest()}]}
            path = root / 'split_9x9.json'
            original = json.dumps(manifest)
            path.write_text(original)
            with self.assertRaisesRegex(ValueError, '利用可能な棋譜がありません.*KM'):
                load_value_splits(root, 9)
            self.assertEqual(path.read_text(), original)
