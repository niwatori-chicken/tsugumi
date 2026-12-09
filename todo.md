# TODO (重要度順)

詳細な経緯と計測値は `../doc/11-b1-qwen38-27b-engine.md`。解決したら `- [x]` にして push する。

- [x] **1. 会話の続きの再利用 (エージェント用途の前提)** — 2026-11-19 完了。thinking オンや再トークン化の差もスナップショットで再利用 (応答開始 2.2 秒 → 0.4〜0.8 秒)。複数会話は 1b へ
  - 今は毎ターン全体を prefill し直している。チャットテンプレートの差で、2 ターン目の先頭が前回の処理済みトークン列と一致しない
    (思考ブロックの扱いなど)。
  - 文脈 3 万トークンのエージェントだと毎ターン 25 秒前後かかる。再利用できれば差分 (数百〜数千トークン) だけで 1 秒前後になる。
  - 案: 最後の `<|im_start|>` の位置で状態 (GDN 状態・conv 履歴・KV 長) を保存しておき、そこから差分を流す (qwen-hyperdrive のやり方)。
    GDN の状態は巻き戻せないので、保存点を持つ必要がある。

- [x] **1a. chunked SDPA を `chunk_start_idx_tensor` 版に替える (途中再開のハング予防)** — 2026-11-19 完了。ウォームアップの網羅も補強し、トレース取得後のプログラム増加 0 を確認 (`scripts/test_prefill_cache.py`)
  - 開始位置を整数で渡す今の呼び方は、開始位置ごとに別のプログラムとしてコンパイルされる可能性がある
    (124K の初回 201 秒 → 2 回目 130 秒)。会話の再利用の差分 prefill は毎回違う位置から始まるので、トレース取得後の初回コンパイルが続く。
    `chunk_gated_delta_rule` で起きたハング (doc/11「会話の続きの再利用」) と同じ種類の問題を招く恐れがある。
  - 開始位置をデバイス上のテンソルで渡せばプログラムは 1 本で済み、`warmup()` で確実にカバーできる。
    公式の generator も、途中から再開する prefill を別にウォームアップしている (`_warmup_prefill_resumed_sweep`)。
  - 確認: 開始位置を変えて何度も prefill し、プログラムキャッシュの数が増えないこと。会話を長く続けても止まらないこと。

- [x] **1b. 複数の会話の切り替え (サブエージェント用)** — 2026-11-19 完了。会話ごとに KV ブロックを分ける方式 (`tsugumi/kvpager.py`)。切り替え 85〜125ms、単独と出力一致
  - 状態が 1 本しかないので、本体とサブエージェントを交互に流すと毎回全部 prefill し直しになる。
  - 案: 会話ごとに KV のページを分ける (GQA カーネルと KV 書き込みカーネルは恒等ページ表が前提なので対応が必要)。
    または、切り替え時に KV と状態をホストに退避する (KV は 68KiB/トークン、3 万トークンで約 2GB)。

- [x] **1c. サーバーのハング検知と自動復旧** — 2026-11-20 完了。タイムアウト 30 秒で 503 → 終了コード 75 → `run_server.sh` がリセットして再起動 (約 1.5 分で復帰)。faulthandler の保険も。`scripts/test_server_hang.sh` で確認
  - 今はデバイスがハングするとホストの完了待ちが戻らず、ロックを握ったまま後続のリクエストもすべて止まる。
    `/health` は常に ok を返すので、外から気づけない。
  - 案:
    - `TT_METAL_OPERATION_TIMEOUT_SECONDS` (既定 0 = 無限) をサーバーで 30 秒程度に設定する。
      ディスパッチの進捗が止まったまま時間が過ぎると、完了待ちが「TIMEOUT: ... potential hang detected」の例外になる。
    - 例外が出たら、そのリクエストと待っているリクエストにエラーを返し、`/health` を 503 にし、ハング専用の終了コードで終わる。
    - 起動用のラッパーがそのコードを見て、`tt-smi -r 0` を 2 回 → 15 秒待つ → 再起動する。
      タイムアウト時に任意のコマンドを実行させる `TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE` も使える。
  - 確認: わざとハングさせる (例: 終わらないカーネル) テストで、エラーを返してから自動で立ち直ること。

- [x] **2. 実務的なベンチマークでの品質評価 → 量子化の改善の判断** — 2026-11-20 完了。方式間 (bfp4 / attn8 / mixed) と Q4_K_M の差は誤差の範囲 (JCQA 95.3%、HumanEval+ 89.0、GPQA 84%)。全部 bfp4 のまま。詳細は doc/11「品質評価」
  - 残り (急がない): llama.cpp CPU で Q8_0 を基準として流す、LLM による採点
  - PPL では全部 bfp4 が bf16 比 +5〜7% (IQ3_XXS 並み) だが、ベンチの正答率には差が出なかった。
  - 方針 (2026-11-19 にユーザーと合意): 自動で採点できるベンチから始める。
    - llm-jp-eval のサブセット (JCommonsenseQA、JSQuAD、JEMHopQA など): 日本語の知識・読解。
    - HumanEval+ (EvalPlus): コード。実行して判定する。
    - MGSM-ja: 多段の数学的推論。thinking オン/オフを比べる。
  - 比較の主眼は量子化方式どうし (全部 bfp4 / mixed / GDN+attn を bfp8)。
    llama.cpp の Q4_K_M は数問程度の目安にとどめる。Qwen のモデルカードの公表値とも比べる (元の品質をどれだけ保っているか)。
  - LLM による採点 (ELYZA-tasks-100 など) とツール呼び出しを使うベンチは後回し。
  - 結果を見て決める: bfp4 のグリッドに合わせた GPTQ / imatrix 付き丸め (速度は不変)、または GDN+attn を bfp8 (+3.6GB、検証 1 回 +9ms 程度)。

- [x] **2b. ツール呼び出し (function calling) への対応** — 2026-11-20 完了。`tools` / `tool_choice` / `tool_calls` / `role: tool`、ストリーミング、並列呼び出し。ターン間の再利用も効く (`scripts/test_tools.py`)。残り: BFCL などでの評価
  - サーバーは OpenAI API の `tools` / `tool_calls` に未対応。エージェントで実用するには必要。
  - チャットテンプレートにツール定義を渡す。生成からツール呼び出しを取り出して `tool_calls` で返す
    (Qwen の `<tool_call>` 形式、ストリーミングでも)。`role: tool` の結果を履歴に入れる。
  - できたら、ツール呼び出しのベンチ (BFCL など) も評価に加える。

- [x] **3. サンプリング (temperature)** — 2026-11-20 完了。デバイスで top-64 → ホストで temperature / top_k / min_p / top_p / seed。下書きが決定的なので「引いた値が下書きと一致したら受理」で厳密。採択率は落ちない (2.2〜2.4/step)。`scripts/test_sampling.py`
  - 今は貪欲法のみ (temperature / top_p は受け取るが無視)。
  - 投機的サンプリング: 下書きを MTP の分布から引き、min(1, p/q) で受理する。デバイスで top-k を取ってホストで処理する案。

- [x] **4b. KV キャッシュの bfp8 化 → 最大文脈をモデル上限の 262,144 へ (ブランチを切って進める)** — 2026-11-20 完了。既定 bfp8・max_seq 262,144 (空き 1.8GiB)。24.5 万トークンの干し草山テスト正解、PPL 不変、12.7 万トークンのデコード 33 → 36 tok/s
  - 今の KV は bf16、(16 attn + 1 MTP) 層 × K/V × 4 head × 256 = 68KiB/token。155,648 トークンで約 10.1GiB。
  - bfp8 (1.0625 B/要素) なら 36.1KiB/token。**262,144 トークン (Qwen3.8-27B の上限) で約 9.0GiB** と、今の 155,648 トークン分より小さい。
    残り約 1GiB は prefill の作業領域に回せる (max_seq と DRAM 断片化の問題、todo 6 も解消)。
  - 長文脈のデコードも KV の読み出しが半分になる (124K で 34 tok/s、短い文脈は 47 tok/s)。
  - 対応が要るもの:
    - 自作カーネル 2 つ: `kernels/kv_write.cpp` (数行の書き込み → タイルの読み出し・書き直し)、`kernels/gqa_attn_reader.cpp` (bfp8 タイルの読み出し)。
    - prefill 側: `paged_fill_cache`、chunked SDPA が bfp8 KV を受けるか確認 (tt_transformers は既定で bfp8 KV)。
    - ホスト側のスナップショット / 会話切り替えは KV に触れないので影響なし。
  - 確認: PPL・KL (bf16 KV と比較)、干し草山テストを 20 万トークン超で、品質ベンチの一部 (JCQA、MGSM)、デコード速度。
  - 4 (prefill 用 attention カーネル) とは KV の読み方を共有するので、どちらを先にやるかで設計を合わせる。

- [ ] **4. GQA を意識した prefill 用 attention カーネル (ブランチを切って進める)** — 2026-11-20 に優先度を下げた (4b を先に)
  - 2026-11-20 の測定 (12.3 万トークンの文脈、1 層、`chunked_scaled_dot_product_attention`、T=1024):
    q chunk 128 + HiFi4 66.8ms (KV 帯域律速) / q chunk 256 + HiFi4 78ms (計算律速、96 単位で 120 コアが埋まらない) /
    q chunk 256 + HiFi2 51.9ms。256 より大きい chunk は L1 に入らない。
  - → **既定を q chunk 256 + HiFi2 にした** (PPL 不変、12.7 万トークンの prefill 125.6 → 110.2 秒、干し草山テスト正解)。
  - KV を 1/6 しか読まない専用カーネルの残りの伸び (見積もり): HiFi4 のままでは計算律速で 62ms 前後 (ほぼ効果なし)。
    HiFi2 で 120 コアを埋めて 42ms 前後 (attention 2 割、123K の prefill 全体で 1 割強、短い文脈ではもっと小さい)。
    やるなら 4b の bfp8 KV の読み方と合わせる。
  - 上流への提案 (KV chain forwarding が causal / chunked では無効) の根拠としては引き続き有効。ユーザーが別途検証予定。

- [ ] **5. デコードの速度** (2026-11-20 着手、ブランチ `decode-speed` を段階ごとに main へ)
  - プロファイル (`scripts/profile_step.py` + `summarize_profile.py`): 本体の検証 59.6ms = 行列積 40.1ms (多くは 390GB/s で頭打ち)
    + GDN 融合カーネル 5.2ms + 小さな op 約 11ms + 隙間 3.5ms。MTP の下書き 1 回 3.96ms のうち lm_head 関連 2.2ms。
  - [x] 下書きの lm_head を 63,168 語に絞る: MTP 3.96 → 2.08ms、`bench_decode.py` 38.2 → 40.2 tok/s (+5%)。
    TypeScript は採択率が下がる (コーパスに JS/TS がない) → コーパスに足す余地あり。
  - [x] n-gram 下書き (プロンプト参照) + T=8 の検証モード: 文脈の末尾 6 トークン以上が以前と一致したら続き 7 トークンを下書きに。
    コードの修正 52 → 83 tok/s、日本語の校正 59 → 115、英文の書き換え 56 → 75。普通の文章は ±1%。出力は不変。
    T=16 ならさらに伸びる (試算: 校正 196、コード 118) が、GDN の状態の保存先が +1.8GB で今は載らない。
  - 残りの候補 (見込み): GDN カーネルを Dv で 2 分割して 96 コア (約 2ms、固定 41µs + 14.8µs/トークンの計算律速)、
    conv と β/減衰の準備をカーネルに取り込む (約 2.5ms)、top-k を 4 行に寄せる (約 0.75ms)。
    T=16 の検証 (状態の保存先を減らす工夫が要る: bf16 で持つ、受理した行だけ再計算する など)。
  - 試してだめだったもの: 行列積のワーカー数・in0_block_w・in0 コア数 (今の既定が最良)、SiLU を gate の行列積に融合 (+27µs で得なし)。
    (2026-11-27 補足: 6144×5120 だけは in0 48 コア・in0_block_w 4 で 56.0 → 49.2µs。1 ステップ 64 本で約 0.44ms、+0.7% 程度の余地。
    `scripts/bench_small_matmul.py --sweep --shapes 6144x5120`)

- [x] **5b. サーバーのロギング** (2026-11-20 ユーザー提案) — 2026-11-20 完了。起動の段階・設定一覧・DRAM、リクエストごとの受付/完了の行、`run_server.sh` も同じ形式。tt-metal の info ログは既定で抑える
  - 起動中に何も出ないので状況が分からない (再起動直後は重みがページキャッシュになく 2〜3 分かかる)。
  - 起動: 段階ごとの進捗と所要時間 (デバイスを開く → 重みの読み込み (n/64 層) → T 行モード → 大きい T の prefill とウォームアップ →
    トレース取得 → 待ち受け開始)。効いている設定の一覧 (KV の dtype、max_seq、下書き語彙、prefill の SDPA、タイムアウトなど) と、
    DRAM の使用量・空き。
  - リクエストごと: 時刻、プロンプト長、再利用 (種類とトークン数)、応答開始までの時間、生成トークン数、tok/s、確定トークン/ステップ、
    終了理由 (stop / 長さ / ツール呼び出し / 切断 / エラー) を 1 行で。
  - Python の `logging` でレベル付き (`TSUGUMI_LOG_LEVEL`)、tt-metal 自体のログとは分けて読めるように。`run_server.sh` の再起動も同じ形式で。

- [ ] **5c. サーバーの API・運用の穴** (2026-11-20 洗い出し、重要度順)
  - [x] `finish_reason` が常に stop / tool_calls だった → max_tokens で打ち切ったら `length` に (2026-11-20)。
  - [x] `stop` (停止文字列) に対応 (2026-11-20)。`presence_penalty`・`frequency_penalty` は 2026-11-24 に対応 (todo 8)。`logprobs` / `top_logprobs` は上位 64 での近似で対応 (2026-11-20)。`n > 1`・`response_format` (JSON 固定)・`logit_bias` は未対応
    (無視したパラメータはログに出す)。
  - [x] 待ち行列の見える化 (2026-11-20): `/health` に busy・待ち数・処理中のリクエスト。待っている間に切断したリクエストは生成しない
    (ロックの獲得を非同期にして 0.25 秒ごとに切断を確認)。
  - [x] 認証なし (`--host 0.0.0.0` で同じネットワークの誰でも使える)。`--api-key` (Bearer) を付ける。
    → 2026-11-22 対応: `--api-key` / `TSUGUMI_API_KEY` (カンマ区切りで複数) / `--api-key-file`。`GET /`・`GET /health`
    以外は Bearer が必要 (401)、`/health` はキーなしだと詳細を出さない。Web UI は 401 でキーを聞いてブラウザに保存。
    キーの比較は定数時間。TLS は扱わない (README: リバースプロキシの後ろに置く)。
  - [x] ボードの状態の見える化 (2026-11-22): `/health` に `board` (tt-smi -s を 10 秒ごと、温度・電力・ファン・AICLK・
    熱トリップ・GDDR エラー)。Web UI の右上に表示。認証ありのときはキーがある場合だけ出す。tt-smi を 0.5 秒ごとに
    叩きながらの生成でも出力 (greedy) と速度は同じ。tt-smi 6.x は telemetry.fan_speed が rpm なので smbus の FAN_SPEED を使う。
    電力はチップ (TDP、上限 150 W) のもので、ボード全体 (TBP 300 W) は上限だけ取れる → `chip_power_w` などの名前にした。
  - [x] thinking オンだと max_tokens に思考のトークンも含まれ、答えの前に切れることがある → `thinking_budget` で思考の上限を別に持つ
    (上限で締めの一文と `</think>` を差し込み、max_tokens は答えだけを数える。2026-11-20)。
  - [x] 長いプロンプトのトークン化がイベントループを止めていた → スレッドで実行 (2026-11-20)。
  - [x] 終了時 (SIGTERM / Ctrl-C) にデバイスを閉じずに落ちていた → 生成を次のトークンで止め、デバイスを閉じて終了コード 0 (2026-11-20)。
  - [x] モデル名が固定だった → 既定はモデルのディレクトリ名、`--served-model-name` (`TSUGUMI_SERVED_MODEL_NAME`、カンマで別名) で上書き。
    リクエストの `model` は検証しない (別名なら返す)。`/v1/models` に量子化・最大文脈 (2026-11-20)。
  - [x] `/v1/completions` (旧形式、logprobs は旧形式) と `/tokenize`・`/detokenize` (vLLM 形式) を追加 (2026-11-20)。

- [ ] **2c. 画像入力 (マルチモーダル)** (2026-11-20 調査、ブランチ `multimodal` で CPU の ViT 版まで完了)
  - [x] CPU の ViT (HF 実装、fp32) → 画像トークンに仮想 ID (画像ごと) → prefill で埋め込みを差し替え、M-RoPE の位置を渡す →
    サーバーの `image_url` (data: / http(s)) → Web UI の添付 (2026-11-20)。HF と位置・cos/sin が一致、8 層の logits の PCC 0.999。
    仮想 ID なので会話の再利用はトークン ID の比較のまま画像を区別できる (ハッシュの別管理は不要だった)。
  - [x] ViT をデバイスへ (2026-11-20、ブランチ `vit-device`、`tsugumi/vision_tt.py`): 1024×1024 で CPU 14.2 秒 → **0.17 秒**。
    重み bfp8 で DRAM 0.52 GiB (空き 1.74 → 1.19 GiB)、CPU の fp32 版との PCC 0.9987〜0.9995。パッチ数を 512 刻みに
    そろえ、全バケットをトレースの取得前にコンパイルする (トレース後に初めて動かしたプログラムは、次のトレース再生の後に
    ハングした)。CPU 版は `TSUGUMI_VISION_DEVICE=0`。
  - [ ] 動画 (`video_url`、フレームごとの時間位置)。必要になったら。
  - モデルは 27 層 ViT (hidden 1152、約 4 億パラメータ、bf16 0.8GB) + 2×2 マージで 5120 次元の埋め込み。deepstack なし
    (`deepstack_visual_indexes` が空) なので、画像トークンの埋め込みを差し替えるだけ。位置は M-RoPE (t, h, w、interleaved、
    section [11, 11, 10])。テキストだけなら 3 軸が同じ値で今の RoPE と一致する。
  - 手順: ViT はまず CPU (torch、1 枚 1〜3 秒の見込み) → prefill で画像トークンの埋め込みを差し替え、RoPE の位置を KV の位置と
    分けて渡す (どちらもホストで作っているので入れやすい) → サーバーで `image_url` (base64 / URL) を受けて HF の前処理
    → Web UI に画像添付 → HF の CPU 実装と次トークンを比べて確認。
  - 会話の再利用はトークン ID だけで一致を見ているので、別の画像でもトークン数が同じだと誤って再利用する。画像のハッシュも比べる。

- [ ] **2d. 公開前の品質評価 (記事とリポジトリのリリースの前提、2026-11-21 ユーザー判断)**
  - LLM as a judge のベンチ (候補: Japanese MT-Bench、ELYZA-tasks-100。採点に使う LLM と費用はユーザーと決める)。
    - [x] Gemini Decision 1 で採点 (2026-11-21、無料枠): ELYZA 4.18 / 5、MT-Bench 8.46 / 10 (1 ターン目 8.62、
      2 ターン目 8.29)。壊した回答での確認では、どれもはっきり減点された (doc/11)。
  - ツール呼び出し・エージェント利用のベンチ (候補: BFCL、τ-bench / τ²-bench)。
    - [x] BFCL v4 (2026-11-21、thinking なし): non_live 84.3 / live 77.9 / multi_turn 58.1。bf16 のサードパーティ計測
      (85.8 / 78.3 / 60.2) と同水準 (doc/11)。irrelevance (-15pt) と parallel (-9.5pt) の差は thinking の有無の可能性。
  - 目的はリリースに耐える品質かの内部確認 (性能を誇示する数字ではない)。比較対象は公表値・サードパーティの数値
    (採点 LLM や設定の違いは注記する)。結果は記事の第 1 部の表と第 4 部へ。
  - llama.cpp Q4_K_M との同条件比較は保留 (2026-11-21): CPU で 1.9 tok/s、MT-Bench だけで 30〜40 時間かかる。
    7 問分の回答は /mnt/HDD/eval/quality/judge/gguf_Q4_K_M/ に残してある。
  - 公表値 (2026-11-21 調査): Qwen 公式のモデルカードに BFCL・MT-Bench・ELYZA はない。BFCL v4 のサードパーティ計測
    (github.com/teacher57/qwen3.8-27b-bfcl-train、bf16、vLLM、FC、thinking あり、temperature 0.001、1 回):
    non_live 85.8 / live 80.5 (README の値。件数から計算すると 78.3) / multi_turn 60.2 (base 72.5、miss_func 53.0、
    miss_param 51.5、long_context 64.0) / irrelevance 79.2 / live_irrelevance 74.9。
    tsugumi の実行は thinking なし・greedy なので、比べるときはこの違いを注記する。
    MT-Bench・ELYZA の Qwen3.8-27B の公表値は見つからなかった。採点 LLM が違うと点数がずれるので、
    絶対値を見て、回答を読んで確かめる。

- [x] **5d. 複数リクエストの同時処理 (バッチデコード)** — 2026-11-23 完了 (ブランチ `multi-user-batch`)。`TSUGUMI_BATCH=N` (最大 8)
  - 32 行 = 最大 8 レーン × 4 行。GDN 融合カーネル (`seg`: レーンごとの初期状態)、GQA・KV 書き込みカーネル (レーンごとの位置とページ表)
    を拡張 (`scripts/test_batch_kernels.py`、全部 PCC > 0.9999)。出力は数値誤差の範囲で 1 本ずつと同じ (`scripts/test_batch.py`: 4 レーンはトークン単位で一致、8 レーンは GQA の分割数の違いで 165〜253 トークン目から分岐)。
  - P150A で計測 (各 1 回): ステップ 1 レーン 65ms / 2 レーン 71ms / 4 レーン 84ms (`scripts/test_batch.py`)。HTTP (`bench_concurrent.py`、
    max_tokens 512、各クライアント 2 リクエスト) で合計 1 本 37.9 / 4 並列 102.2 (2.7 倍) / 8 並列 152.5 tok/s (4.0 倍)。
  - 残り: 新しいプロンプトの prefill 中はレーンが止まりがち (受付 1 件 約 0.65 秒、短いプロンプトは 4 行ずつの prefill)。
    レーンでの n-gram 下書き (8 行のレーン)。GDN カーネルをレーンでコアに分ける (8 レーンで約 20ms/ステップの再帰)。

- [ ] **6. 大きい T の prefill の細かい改善**
  - [x] slice と要素ごとの op の融合 (2026-11-25): GDN の gated RMSNorm カーネル (cgdr の head-major 出力から)、conv の q/k/v
    分割出力と履歴の取り出し、w2 の K 詰め。1 チャンク (T=2048) 911 → 765ms、prefill +17〜19%、PPL 不変 (doc/11)。
    残り: 行列積の出力の N (5152 → 5120) の slice 15ms (全重みの K を詰め直す必要がありデコードに響く)、attention の RoPE 約 17ms、
    cgdr 内の g/β の並べ替え 12ms (ttnn 側)。
  - [x] T=2048 のバケット (2026-11-24、既定にした): 作業用の DRAM のピーク 298 → 422 MiB (+124 MiB)、常駐 +10 MiB。
    prefill 8K +10%、32K +18%、13.1 万 84 秒 (1,561 tok/s)、24.5 万 307 → 205 秒 (干し草山テスト正解)。
    出力は T=1024 と同じ。起動のウォームアップ +20 秒。`scripts/measure_prefill_dram.py`。
  - [x] ~~作業領域を減らして max_seq を 163,840 に戻す~~ → 4b (bfp8 KV) で max_seq 262,144 になり解消。

- [x] **8. サンプリングのペナルティ (presence / frequency) と、temperature がないときの既定値** — 2026-11-24
  - pi (コーディングエージェント) で、圧縮の後に直前のメッセージを写し続ける繰り返しが出た。pi は temperature を送らず、
    tsugumi は貪欲法だった (同じリクエストの再送で同じ出力)。
  - `temperature` がなければモデルカードの推奨値 (thinking オフ 0.7/0.8/20 + presence 1.5、オン 1.0/0.95/20)。
    `--sampling-defaults greedy` で以前の動作。presence / frequency は生成トークンが対象、行ごとに「生成済み + その行より前の下書き」で数えるので
    投機的デコードでも厳密 (scripts/test_sampling.py の 4: 貪欲法 + ペナルティで 1 トークンずつと全一致)。repetition_penalty は未対応。
  - 以下は当初のメモ:
  - 今は受け取らない (無視)。2026-11-20 時点で、打ち切られた出力 (MGSM 14〜22 問、GPQA 3 問) に繰り返しループはなく、
    どれも長く考え続けたもの。ループ対策は Qwen 推奨のサンプリング (temperature 0.6〜0.7、top_k 20) で足りる見込み。
  - やるとき: ホストの top-64 のうち既出トークンの logit を下げてから引く。行ごとに「そこまでに受理したトークン」を既出とすれば
    投機的デコードでも厳密。ただし上位が大きく下がると、65 位以下の繰り上がりが見えない近似になる (1.5 程度なら影響は小さい)。
  - きっかけ: 実際にループが出た、または使うクライアントがペナルティ前提の設定を送ってくる。

- [ ] **7. 公開・文書化**
  - [x] リポジトリの公開 (2026-11-22、github.com/niwatori-chicken/tsugumi、v0.1.0)。
  - 開発記録 (TT-NN / Metalium の落とし穴、精度の切り分け手順) を記事・文献としてまとめる。素材は doc/11。

- [ ] **8. Inkling 2 Mini を P100A (DRAM 7 バンク) で動かす** (2026-12-05、後回しとユーザー判断)
  - `tsugumi/inkling/moe_kernel.py:98` の expert 重みの並べ替えが DRAM 8 バンク (P150A) 決め打ちで、P100A では読み込み時に TT_FATAL (shard core (7, 0) has no DRAM bank)。`dev.dram_grid_size()` から取る形に直す。
  - 直したら `scripts/inkling_check.py --traced --gen 32` で、moe-probe 由来の `in0_tune` を切った状態 (Inkling 側は `in0_tune=False`) の確認も。

- [ ] **9. MoE モデルでバッチ (test_batch.py) が落ちる** (2026-12-06 確認、既存の問題)
  - Qwen3.6-35B-A3B で `scripts/test_batch.py 4 64` が capture_spec 中の GQA カーネルで「静的 CB が L1 のバッファと衝突」(core (0,0)、L1 バッファ 1198080 < CB 終端 1234944)。`TSUGUMI_MOE_BL=0` (従来の配置) でも同じなので experts-dram 由来ではない。
- [ ] **10. 環境変数の整理** (2026-12-07、ユーザー判断で後で根本から)
  - 2026-12-07 に全部 `env()` 経由に揃えた (`TSUGUMI_` / `TSUMI_` / `QE_` / 接頭辞なしの順に読む)。残る問題:
    - 数が多い (100 前後)。製品の設定・実験の切り替え・カーネルのデバッグ (`QSA_DBG` など) が同じ名前空間に混ざっている。
    - 既定値が呼び出しごとに散らばっていて、一覧がない (README・debugging.md の表は手書き)。
    - モデル別 (`QWEN4_*`、`MOE_*`、Inkling) の接頭辞の付け方が不統一。決着した実験の切り替えは消してよいものが多い。

- [ ] **11. tt-metal / ttnn を 0.83 に移行する** (2026-12-09、いずれ必要とユーザー判断)
  - 今は `~/tt-metal` のソースビルド (`v0.79.0-dev20260916-3-g5f02a6718f4`) を venv に editable で入れて使っている (`create_venv.sh --python-version 3.12`)。
  - 2026-12-09、venv に PyPI の ttnn 0.83.0 が入ってしまったときに試した結果:
    - 重みの読み込みとデコードの準備は通った。
    - 自作カーネルのコンパイルで止まった。`kernels/hc_pre_compute.cpp` の `copy_tile_to_dst_init_short`、`mul_tiles_init` が未宣言。
    - 計算 API の名前が変わっているので、`kernels/*.cpp` (数十本) を全部見直す必要がある。
  - 移行後は、全モデル (Qwen3.8-27B、Qwen3.6、Qwen4、Inkling) の速度・PPL・干し草山テスト・`test_reuse` をやり直す。
  - transformers も 5.12 → 5.2x になる。Qwen4 の `tokenizer-compat` は 5.24 で確認されたもの。
