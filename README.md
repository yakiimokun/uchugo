# uchugo

## MCTS AI（PUCT）

対局設定の黒・白それぞれで「MCTS AI」を選択できます。「PolicyValue AI」を相手に
指定すると、同じ盤サイズの同じ学習済み重みで着手方法を比較できます。
両者とも `config.json` の `policy_model_paths` と `value_model_paths` を使います。
MCTS の既定値は1手あたり `"mcts_simulations": 64`、探索係数は
`"mcts_c_puct": 1.5` です。前者は正の整数、後者は正の有限数を指定します。

毎手新しい木を作り、全合法手とパスに Policy の確率を割り当て、PUCT で
読む手を選びます。葉では手番側の Value を使い、親に戻るごとに符号を反転します。
実戦では訪問回数が最多の手を選び、同数なら Policy 確率を優先します。
連続パス時は地・アゲハマ・コミによる既存の簡易日本式計算を使います。
死石の自動判定は含みません。3面入力の Value 自体にはコミは入りません。

次の例では黒白を交代して応答時間と勝敗を測れます。パスは実際の重みに合わせてください。

```bash
python3 scripts/benchmark_policy.py --board-size 19 --games 2 \
  --policy-model policy_19x19.pt --value-model value_19x19.pt \
  --simulations 64 --c-puct 1.5 --opponent policyvalue
```

`--simulations` を省略すると従来の選択方式です。探索回数を増やすと
思考時間も長くなります。同一条件での着手は決定的なので、同じ先後の反復だけでは
棋力差を推定できません。

### CPU・MPS の切り替え

GUIでは `config.json` の `"inference_device": "mps"` で Policy と Value の両方を
Apple GPU に配置します。省略時は `"cpu"` です。MPS 非対応環境で明示的に
MPS を選ぶとエラーになります。重みは一度 CPU で読み込んでから移動します。
木の操作・合法手判定は CPU で行います。対局ベンチマークでは
`scripts/benchmark_policy.py` に `--device mps` または `--device cpu` を指定します。

両デバイスを比較する場合はリポジトリ直下で次を実行します。
棋譜には指定手までの着手が必要です。置き石や盤面編集には対応していません。
設定内の相対モデルパスは設定ファイルのディレクトリを基準に解決します。

```bash
python3 -m scripts.benchmark_mcts_devices game.sgf --moves 13 21 101 181 --simulations 64 --repeats 6
```

指定手の直前で同じ履歴・アゲハマ・コミを使い、毎回新しい木を探索します。
モデル読み込み・初回ウォームアップ・棋譜再生は計測外です。実行順を交互に変え、
MPSの完了待ちを含む1手の中央値と、全試行で着手が一致したかを表示します。

## OGS からの棋譜収集

OGS（Online-Go Server）の公開 API から、指定した対局者の完了済み棋譜を
収集できます。ログインや DB は不要です。既存の依存パッケージだけで動作し、
新しいパッケージの追加はありません。

取得先はリポジトリ直下の `config.json` の `ogs_origin` で指定できます。
設定例は `config.sample.json` にあります。ファイルまたはキーがない場合は
`https://online-go.com` を使います。別ファイルを使う場合は
`--config /path/to/config.json` を指定してください。

```json
{
  "ogs_origin": "https://online-go.com"
}
```

値はパスを含まない HTTPS URL にしてください（末尾の `/` は省略可）。
一覧、SGF、robots.txt の取得先に共通で適用されます。
変更先も OGS と同じ API 形式に対応している必要があります。
取得先を変更する場合は `--output` で別の保存先を指定し、取得履歴を分けてください。

OGS のプロフィール URL が `https://online-go.com/player/12345/` なら、
対局者 ID は `12345` です。以下の ID を取得対象の ID に置き換え、
リポジトリ直下から実行してください。

```bash
python3 scripts/crawl_sgf.py --player-id 12345 --board-size 9 --max-games 100
```

`--player-id` は複数回指定できます。対象の棋力は指定した対局者によって
異なり、このコマンドが高段者の棋譜を自動選別するわけではありません。
`--board-size` を省略すると9・13・19路を収集します。
期間を指定する場合は次のようにします。日付は UTC の終局日で、両端を含みます。

```bash
python3 scripts/crawl_sgf.py --player-id 12345 --player-id 67890 \
  --board-size 19 --since 2025-01-01 --until 2025-12-31 \
  --max-games 100 --max-pages 40
```

- 既定の保存先は `data/sgf/raw/ogs` です。`--output` で変更できます。
  保存された SGF は既存の `scripts/train_policy.py`、`scripts/train_value.py`
  から `--input data/sgf/raw` で読み込めます。
- 一覧を終局日の新しい順に1ページ50局ずつ調べます。`--max-pages` は
  全対局者合計の上限（既定20）です。期間外のページも数えるため、
  古い棋譜が必要なら上限を増やすか `--start-page` を指定してください。
- `--max-games` は SGF の取得を試みる件数の上限で、新規保存数ではありません。
  重複や不正な SGF も数えます。既に取得・検証済みの棋譜は再取得しません。
  同じコマンドで再実行すると、一覧の範囲内にある未取得の棋譜を収集します。
- 保存前に既存の学習用パーサーで、勝敗、盤面サイズ、本譜の合法手を検証します。
  無効試合、進行中の対局、連碁は除外します。勝敗不明、解析不能、
  一覧との盤面サイズ不一致なども除外し、理由を取得履歴に記録します。
- `crawl_manifest.json` に取得元 URL、取得時刻、コミ・ルールなどのメタデータ、
  保存ファイル名、SHA-256、除外理由を保存します。除外済み SGF も再取得を省略します。
  再検証したい場合は、収集停止中に該当する対局 ID の履歴を削除してください。
- 同じ保存先の SGF を SHA-256 で比較し、同一バイト列を重複保存しません。
  コメントや文字コードだけ異なる同一対局までは判別しません。
  学習・検証データを分割する前には、別の取得元を含む棋譜の重複にも注意してください。
- 通信間隔は既定2秒、最小1秒です。`robots.txt` の禁止指定・取得間隔と
  `Retry-After` を尊重します。一時エラーの再試行は既定3回です。
  長い待機指定や再試行しても解消しない制限・通信障害では停止します。
  HTTP のリダイレクト、ログイン、非公開棋譜には対応しません。
- 中断しても保存済み SGF と取得履歴は残ります。同じ保存先への同時実行は
  ロックファイルで防ぎます。強制終了で `.crawl.lock` が残った場合は、
  他の収集処理が動いていないことを確認してからそのロックを削除してください。

取得元は [OGS の公式 API](https://docs.online-go.com/) です。
現時点の対応先は OGS のみです。収集対象の利用条件に従って利用してください。

## 診断SGFの保存

対局中に `File` → `Save Diagnostic SGF...` を選ぶと、現在までの着手を
SGFへ保存できます。盤面サイズ、コミ、対局者、PASS、現在の手番に加え、
PolicyValue AIの着手にはPolicy確率、Value、合成スコア、係数、評価した候補手が
コメントとして記録されます。

## Benson判定とPASS

PolicyValue AIは `src/benson.py` のBenson判定で、双方の無条件生きの連を
調べます。領域内の全空点が連の呼吸点である領域を数え、二つ未満の連と
その連に依存する領域を、変化がなくなるまで除去します。
相手石を含む領域も判定できますが、着手評価では相手石を含まない確定眼に
限定して減点します。自分の眼埋めは `max(1, 生きの保証を失う既存石数)`、
相手の確定眼への侵入は1点を、従来の合成スコアから引きます。
この減点は調整前のヒューリスティックであり、死石数や目数ではありません。

Policy上位が眼埋めで占められる場合は、眼以外の通常手も追加してValueで
比較します。残る候補が不利な眼埋めだけならPASSを選びやすくなりますが、
無条件生きだけを理由にPASSを強制しません。未認定の連は死石扱いせず、
セキ・コウ・ヨセや正確な終局採点は別途判断が必要です。
Valueを使わないPolicy単独モードには適用しません。再学習は不要です。

診断SGFには双方のBenson生き石数、各候補の `own_eye`、`opponent_eye`、
`lost_alive`（生きの保証を失う石数）、`benson_penalty` を記録します。
アルゴリズムの原典は
[Benson, Life in the Game of Go (1976)](https://webdocs.cs.ualberta.ca/~games/go/seminar/2002/020717/benson.pdf)
です。

## Policy Network の学習

Policy・Value の学習は、検証lossが5エポック連続で最良値を更新しないと
早期終了します。`--patience 3` のように待機回数を指定でき、
`--patience 0` で早期終了を無効化できます。lossが同値の場合も停滞に数え、
改善すると連続回数を0に戻します。終了時は最後の重みではなく、
検証lossが最小だった時点の重みを保存します。`--epochs` は学習回数の上限です。
検証を無効にした動作確認（`--validation-fraction 0`）では早期終了せず、
指定エポック数まで実行します。

訓練用・検証用の割り当ては、初回の学習開始時に入力フォルダの
`split_19x19.json`（9路・13路ではそれぞれのサイズ名）へ保存します。
同じ入力フォルダを使う Policy と Value は、この分割ファイルを共有します。
以後は検証用棋譜とその順序を固定し、新しく追加された有効な棋譜は
すべて訓練用に追加します。追加後に検証用の割合を20%へ調整し直すことはありません。

`--validation-fraction` と分割用の `--seed` は初回の割り当てにだけ使います。
保存後にこれらを変更しても検証用棋譜は変わりません（seed はモデル初期化・
訓練の乱数には引き続き適用されます）。初回は従来と同じ分割方式なので、
棋譜一式・割合・seed が前回と同じなら、前回と同じ検証用棋譜を保存できます。
初回保存前に棋譜を追加した場合、過去の割り当てを自動復元することはできません。

固定した検証棋譜の削除・内容変更・読み込み失敗はエラーにします。
追加棋譜が検証棋譜と同一バイト列の場合も、訓練への混入を防ぐため停止します。
コメントや文字コードなどが異なる同一対局までは検出しません。
入力フォルダを移す場合は、SGF の相対配置と分割 JSON を一緒に保持してください。
`--validation-fraction 0` は分割未保存時の動作確認用で、JSON を作成しません。
分割保存後は、検証棋譜を訓練側へ回さないため、この指定はエラーにします。
強制終了で `split_19x19.lock` などが残った場合は、分割処理が動いていないことを
確認してからロックを削除してください。

Policy・Value の訓練局面には既定で回転・反転によるデータ拡張を適用します。
読み込みごとに、0・90・180・270度の回転と左右反転の組み合わせ8通りから
1つをランダムに選び、盤面の全チャンネルを同じように変換します。
Policy では正解手も同じように変換し、パスはそのままです。
Value の勝敗ラベルは変えません（回転・反転しても手番視点の勝敗は同じです）。
棋譜単位で分割した後の訓練データだけが対象で、検証用データや元のSGFは変更しません。
1エポックの局面数は変わらず、全8通りを毎エポック処理する方式ではありません。
同じデータ・seed・実行条件なら変換の乱数系列を再現できます。
比較するときは `--no-augment` で無効化できます。
拡張後の訓練top-1は変換した局面での値なので、過去の拡張なしの値とは
条件が異なります。効果は固定した検証棋譜でのloss・top-1や対戦結果で比較してください。

リポジトリ直下から実行します。まず `requirements.txt` の依存関係を導入し、
`data/sgf/raw` 以下に9路・13路・19路のSGF棋譜を置きます。
学習と検証の局面が同じ棋譜に由来しないよう、分割はSGFファイル単位で行います。

```bash
python3 -m pip install -r requirements.txt
python3 scripts/train_policy.py --input data/sgf/raw --board-size 19 \
  --output data/sgf/processed/policy_19x19.pt
```

標準設定で検証するには、対象の盤面サイズの有効なSGFが2棋譜以上必要です。
1棋譜で学習処理だけを確認する場合は `--validation-fraction 0` を指定できますが、
その結果から未知の棋譜に対する性能は判断できません。
GUI の「PolicyValue AI」には、同じ盤面サイズで学習した Policy と Value の両方が必要です。
Policy・Value ともに空点・手番の石・相手の石の3面だけを入力します。
SGF のコミ（KM）は省略できます。不正な値を持つ棋譜は除外します。
検証棋譜を訓練側へ移したり、別の棋譜で補充したりせず、元の分割を保持します。
ファイルの欠落・内容変更、利用可能な検証棋譜が0件の場合は停止します。
除外によって検証対象が減るため、以前の検証lossとの単純比較はできません。
得点計算には設定画面・GTPで指定されたコミを使用します。
4面入力で学習したValue重みは使用できません。3面入力の重みを使うか、再学習してください。
Value の学習例は次のとおりです。

```bash
python3 scripts/train_value.py --input data/sgf/raw --board-size 19 \
  --output data/sgf/processed/value_19x19.pth
```

学習後、`config.json` に盤面サイズ別の重みのパスを指定し、
対局設定で「PolicyValue AI」を選んでください。例えば19路では次のように設定します。

```json
{
  "policy_model_paths": {"19": "data/sgf/processed/policy_19x19.pth"},
  "value_model_paths": {"19": "data/sgf/processed/value_19x19.pth"}
}
```

従来の `policy_model_path` と単一の `value_model_path` も、サイズ別設定がない場合に使用できます。
Value の重みが設定されていない場合、GUI はエラーを表示し対局を開始しません。

## 対戦評価

学習済みのモデルを、黒白を交代して Random AI と対戦させます。

```bash
python3 scripts/benchmark_policy.py --policy-model data/sgf/processed/policy_9x9.pth --opponent random --games 20
```

PolicyValue AI は `--value-model` を加えて指定します。`--policy-weight` と
`--value-weight` で予測の合成係数を切り替えられます。省略時は PolicyValue AI
の既定値を使います。盤面サイズは `--board-size` で指定します（既定は9路）。

```bash
python3 scripts/benchmark_policy.py --board-size 19 \
  --policy-model data/sgf/processed/policy_19x19.pth \
  --value-model data/sgf/processed/value_19x19.pth \
  --policy-weight 1 --value-weight 0.001 --opponent random --games 20
```

KataGo と比較する場合は `config.json` の `katago` 設定を用意し、
`--opponent katago` を指定します。`--seed` は Random AI の乱数を固定します。
勝率の分母は決着局のみで、持碁は半勝とします。上限手数 (`--max-moves`、
既定は盤面の交点数の3倍)
に達した局やスコアを取得できない局は未決着として表示します。PASS回数は
未決着局を含む全対局で、AIと対戦相手ごとに集計します。
着手時間は各エンジンの `genmove` 応答に要した壁時計時間の平均です。
モデルの読み込みや KataGo の起動、盤面の初期化、相手への着手通知は含みません。
内蔵エンジンの終局スコアは簡易日本ルールで計算し、死石の合意処理は含みません。
