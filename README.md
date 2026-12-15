# factorio-clef2

Factorio 2.1 ヘッドレス環境をクリーンルーム自作 Lua Mod と JSON プロトコルで駆動し、**System 1（`Clef-2` `/v1/systemone`）× System 2（`Qwen4` 思考・ツール実行）** のハイブリッド自律エージェントを検証するための実験基盤です。

> **English Summary:** A clean-room Factorio 2.1 headless Lua control mod, JSON observation/action harness, System 1 (`Clef-2` `/v1/systemone`) + System 2 (`Qwen4` with AI-owned workspace & sandboxed Python simulator) hybrid agent framework, and self-contained 2D HTML5 Canvas / H.264 MP4 replay renderer.

---

## 主な特徴

- **クリーンルーム自作 Lua Mod（`clef2_agent`）**: RCON `/clef2` 経由の構造化 JSON 観測と、無チートな `on_tick` 行動プリミティブ（移動・採掘・自然障害物伐採 `clear_obstacles`・クラフト・向き指定配置＋自己衝突自動退避・搬出入・研究・待機）を提供。
- **System 1 × System 2 ハイブリッド制御**:
  - **System 1 (`Clef-2` `/v1/systemone`)**: 0 出力トークン・250〜500 ms 帯で合法候補行動の即断とスタック検知を担当。
  - **System 2 (`Qwen4` OpenAI 互換 API)**: 低確信・スタック時のみ起動し、AI 自身のワークスペース（`notes.md` / `coords.json`）とサンドボックス Python 計算機（レシピ原価・採掘機排出座標・蒸気発電レイアウト検算）で計画立案。
- **ゼロ依存 2D リプレイレンダラ**: 外部 CDN 不要の単一 HTML5 Canvas ビューアと Pillow + `ffmpeg` による H.264 MP4 を生成（エンティティ向き・AI ノート・座標ブックマーク・Python 実行ログ・S1/S2 判定テレメトリをステップ単位で可視化）。

---

## アーキテクチャ

```mermaid
flowchart LR
    F["Factorio 2.1 Headless<br/>clef2_agent Lua Mod"] <-->|"RCON /clef2<br/>JSON Obs / Action"| H["Python Harness<br/>FactorioEnv &amp; AgentRunner"]
    H -->|"候補行動 + 状態<br/>/v1/systemone"| S1["System 1: Clef-2<br/>0 output tok 高速ゲート"]
    S1 -->|"高確信: 即実行"| H
    S1 -->|"低確信 / Stuck"| S2["System 2: Qwen4<br/>/v1/chat/completions"]
    S2 <-->|"write_note / set_coord<br/>run_python"| WS["AI Workspace<br/>notes.md / coords.json<br/>Python Sandbox"]
    S2 --> H
    H -->|"trajectory.json"| R["2D Replay Renderer<br/>HTML5 Canvas / H.264 MP4"]
```

---

## 到達マイルストーン（Tier 1〜Tier 7・実機 `seed=12345` / `99999`）

無チートキャラクター・固定シード・AI 自作ワークスペース（ハーネス自動座標収集なし）での検証結果サマリーです。

| Tier | タスク | 達成条件 | Qwen4 単独（思考＋WS） | Hybrid v3（Clef-2 S1 + Qwen4 S2） | 主な成果 |
|---|---|---|---|---|---|
| **Tier 1** | `freeplay_smelt` | 炉を建設し鉄板を製錬 | **PASS**（20 st / 30,460 out） | **PASS**（13 st / **25 out** / 0.0% err） | 未知シード `99999` では S1 のみ **11 st / 0 out / 22.1s** で完走 |
| **Tier 2** | `freeplay_drill_strict` | 鉄鉱床上に採掘機を設置・燃料投入・稼働 | **PASS**（27 st / 38,551 out / 0.0% err） | **PASS**（29 st / **18,470 out** / 0.0% err） | 全バリアント 100% PASS・AI 自身が `coords.json` で遠方帰還 |
| **Tier 3** | `freeplay_auto_smelt_chain` | 採掘機→隣接炉へ直接搬入する自動製錬チェーン | **PASS**（49 st / 112,679 out / 6.1% err） | **PASS**（**33 st / 30,783 out / 0.0% err**） | Hybrid が単独思考比で **出力 tok -72.7%・実時間 -67.8%・エラー 0%** |
| **Tier 4** | `freeplay_red_science` | 採掘機稼働＋3段階トリガー技術解放＋`lab`＋赤サイエンスパック×2 | **PASS**（**32 st / 17 ms / 66,866 out / 3.1% err**） | **PASS**（**43 st / 17 ms / 49,394 out / 4.7% err**；`need_system2` 単体版は **103 st / 1.9% S2 / 281.8s / 5,614 out** で PASS） | **両系統 100% PASS**・`mining_target_obstructed` **0 件完治**・全 3 トリガー技術解放 |
| **Tier 5** | `freeplay_steam_lab` | 蒸気発電設備一式＋研究所通電＋`automation` 研究進行 | **2/2 シード PASS**（`99999`: **68 st / 0.0% err**、`12345`: **75 st / 22 ms**） | **PASS**（`99999`: **63 st / 22 ms / 95,445 out [-43.7%] / 1.6% err**） | **Hybrid 初 Tier 5 完全 PASS**（Qwen4 単独より 5 歩少ない 63 歩・出力 tok -43.7%・実時間 -49.2%・stuck 0） |
| **Tier 6** | `freeplay_red_science_auto` | 蒸気発電＋通電 `assembling-machine-1`（赤パック自動生産）＋インサータ供給＋研究進行 | **2/2 シード PASS**（`99999`: **131 st / 28 ms / 0.0% err**、`12345`: **157 st / 29 ms / 2.5% err**） | **PASS**（`99999`: **137 st / 28 ms / 190,590 out [-28.2%] / 3.6% err**） | **Hybrid 初 Tier 6 完全 PASS**（蒸気発電→`automation` 完遂→赤パック自動生産ライン＋`logistics` 15% 進行・出力 tok -28.2%） |
| **Tier 7** | `freeplay_green_science_auto` | 蒸気発電＋通電組立機群（緑パック `logistic-science-pack`＋中間部品 `transport-belt`/`inserter`）＋インサータ供給＋緑研究進行 | **33 ms 到達**（`99999`: **0.4% err**, `logistic-science-pack` 75 赤研究完了・緑パック×6 生産・`landfill` **12% 進行**；`12345`: 26 ms / `logistic-science-pack` 40%） | ハーネス・静的レイアウト計算 (`green_science_auto_layout`)・終了判定・テスト完備 | 初挑戦で緑研究実進行・両組立機配置・インサータ接続まで到達（残課題は緑組立機への電柱 0.1 タイル届き不足のみ） |

---

## Hybrid 差し戻し条件 A/B 比較（Phase 9.5・実機 2-GPU）

System 1（`Clef-2` `/v1/systemone`）から System 2（`Qwen4` `/v1/chat/completions`）へのエスカレーション条件 3 バリアント（`--variants hybrid_escalation_ablation`）を、Tier 4 (`seed=12345`)・Tier 5 (`seed=99999`)・Tier 6 (`seed=99999`) の計 9 ラン（`--parallel 3`）で実機比較しました。

| Variant | 差し戻し条件 | Goal (T4/T5/T6) | 平均歩数 | 平均ゲーム時間 | 平均実時間 | S2 率 (前半→後半) | 理由別 (`conf/marg/ns2/stuck`) | 合計出力 tok | 平均エラー率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`hybrid_v3_think_soft`**（既定） | `conf<0.55`, `margin<0.15`, `stuck>=0.70` | **3/3 (100%)** | **81.0** | **828.3s** | 1,311.0s | 61.3% (56.7%→65.8%) | `149 / 74 / 0 / 0` | **335,429** (-33.1% vs Qwen4) | 3.3% |
| `hybrid_v3_no_margin_conf04`（A） | `conf<0.40`, `margin=0`, `stuck>=0.70` | 1/3 (33.3%) | 146.3 | 1,062.5s | 2,174.9s | 62.2% (53.9%→70.5%) | `273 / 0 / 0 / 42` | 641,474 (+91.2% vs 既定) | 3.5% |
| `hybrid_v3_need_system2_only`（B） | `need_system2>=0.50`, `stuck>=0.70` | 1/3 (33.3%) | 161.0 | 879.6s | **831.8s** | **12.2%** (2.1%→22.3%) | `0 / 0 / 56 / 11` | **149,159** (-55.5% vs 既定) | **3.0%** |
| *参考: `qwen4_workspace_think_soft`* | S2 単独（Tier 4/5/6 同一タスク・シード） | 3/3 (100%) | 77.0 | 735.6s | 2,058.1s | 100.0% | — | 501,741 | 1.0% |

- **結論**:
  1. **`hybrid_v3_think_soft`（`conf=0.55`）が唯一の 3/3 完全 PASS** かつ単独 Qwen4 比で **出力トークン -33.1%**・`stuck=0` を達成（`low_margin` 74 件は全件 `low_confidence` と同時発火しており、`conf=0.55` 下では冗長）。
  2. **`conf=0.40` への緩和（パターン A）は逆効果**：境界確信（`0.40〜0.55`）の配置ミス（流体/電力ポート不整合）を許容した結果、スタック回復で出力トークンが **+91.2%** 増加し PASS 率が `3/3 → 1/3` に低下。
  3. **`need_system2` 単体（パターン B）は高効率だが反応型**：Tier 4 を **1.9% S2・281.8s・5,614 出力 tok** で突破する一方、Tier 5/6 では内陸誤配置後に確率が上昇する事後発火型のため、空間配置のみ `conf=0.55` を維持する行動種別ゲートとの併用が有望。

---

## 2D リプレイのサンプル

[`examples/replays/`](examples/replays/) に、ブラウザで直接開ける軽量な単一 HTML5 Canvas リプレイ（各 500 KiB 以下・外部 CDN 不使用）を同梱しています。

- [`tier1_freeplay_smelt_seed99999_hybrid_v3.html`](examples/replays/tier1_freeplay_smelt_seed99999_hybrid_v3.html) — Tier 1 未知シード `99999`（Hybrid v3 PASS・11 steps・0 output tok）
- [`tier2_freeplay_drill_strict_seed12345_hybrid_v3.html`](examples/replays/tier2_freeplay_drill_strict_seed12345_hybrid_v3.html) — Tier 2 採掘機稼働（Hybrid v3 PASS・29 steps・エラー 0%）
- [`tier3_freeplay_auto_smelt_chain_seed12345_hybrid_v3.html`](examples/replays/tier3_freeplay_auto_smelt_chain_seed12345_hybrid_v3.html) — Tier 3 採掘機→炉 自動製錬チェーン（Hybrid v3 PASS・33 steps・エラー 0%）
- [`tier4_freeplay_red_science_seed12345_qwen4.html`](examples/replays/tier4_freeplay_red_science_seed12345_qwen4.html) — Tier 4 赤サイエンスパック（Qwen4 単独 PASS・32 steps・全 3 トリガー技術解放）
- [`tier4_freeplay_red_science_seed12345_hybrid_v3.html`](examples/replays/tier4_freeplay_red_science_seed12345_hybrid_v3.html) — Tier 4 赤サイエンスパック（Hybrid v3 PASS・55 steps・`mining_target_obstructed` 0 件）
- [`tier4_freeplay_red_science_seed12345_hybrid_need_system2.html`](examples/replays/tier4_freeplay_red_science_seed12345_hybrid_need_system2.html) — Tier 4 赤サイエンスパック（Hybrid `need_system2` 単体 PASS・103 steps・**98.1% S1 / 1.9% S2・281.8s・5,614 out tok**）
- [`tier5_freeplay_steam_lab_seed99999_qwen4.html`](examples/replays/tier5_freeplay_steam_lab_seed99999_qwen4.html) — Tier 5 蒸気発電＋研究所通電（`seed=99999` Qwen4 単独 PASS・68 steps・エラー 0%・自己衝突自動退避作動）
- [`tier5_freeplay_steam_lab_seed99999_hybrid_v3.html`](examples/replays/tier5_freeplay_steam_lab_seed99999_hybrid_v3.html) — Tier 5 蒸気発電＋研究所通電（`seed=99999` **Hybrid v3 初 PASS**・**63 steps**・出力 tok -43.7%・エラー 1.6%）
- [`tier5_freeplay_steam_lab_seed12345_qwen4.html`](examples/replays/tier5_freeplay_steam_lab_seed12345_qwen4.html) — Tier 5 蒸気発電＋研究所通電（`seed=12345` Qwen4 単独 PASS・75 steps・2/2 シード制覇）
- [`tier6_freeplay_red_science_auto_seed99999_qwen4.html`](examples/replays/tier6_freeplay_red_science_auto_seed99999_qwen4.html) — Tier 6 赤パック自動生産ライン＋研究進行（`seed=99999` Qwen4 単独 PASS・131 steps・28 マイルストーン・エラー 0%）
- [`tier6_freeplay_red_science_auto_seed12345_qwen4.html`](examples/replays/tier6_freeplay_red_science_auto_seed12345_qwen4.html) — Tier 6 赤パック自動生産ライン＋研究進行（`seed=12345` Qwen4 単独 PASS・157 steps・29 マイルストーン・木/岩伐採 `clear_obstacles` 作動・2/2 シード制覇）
- [`tier7_freeplay_green_science_auto_seed99999_qwen4.html`](examples/replays/tier7_freeplay_green_science_auto_seed99999_qwen4.html) — Tier 7 緑パック自動生産ライン＋緑研究進行（`seed=99999` Qwen4 単独 33 マイルストーン・エラー 0.4%・`logistic-science-pack` 解放＆`landfill` 12% 進行）

---

## クイックスタート・再現手順

### 1. 事前準備

1. **Factorio 2.1 Headless の入手**: 本リポジトリには Factorio 本体・アセット・セーブデータは含まれません。公式サイト <https://factorio.com/download-headless> から Linux Headless 版を入手・展開してください。
2. **推論サーバー（実モデル検証時）**:
   - 推論ランタイム: [`kusuriya-labs/shelf`](https://github.com/kusuriya-labs/shelf)（`/v1/systemone` および OpenAI 互換 `/v1/chat/completions` 対応）
   - System 1 モデル（EXL3-INT8 量子化版）: [`kusuriya-labs/Clef-2-EXL3-INT8`](https://huggingface.co/kusuriya-labs/Clef-2-EXL3-INT8)
   - FIM 特殊トークン抑制テーブル: [`configs/clef2_fim_logit_bias.txt`](configs/clef2_fim_logit_bias.txt)（`shelf --logit-bias-file` で利用可能）

### 2. インストール

```bash
pip install -e ".[dev]"
```

### 3. 環境変数

| 環境変数 | 用途 | 既定値 |
|---|---|---|
| `FACTORIO_BIN` | Factorio 2.1 headless バイナリへのパス | `PATH` 上の `factorio` |
| `FACTORIO_WORK_DIR` | 各ランの隔離ワークディレクトリ保存先 | システム一時ディレクトリ配下 |
| `SHELF_OPENAI_URL` | System 2 OpenAI 互換サーバー URL | `http://127.0.0.1:8000` |
| `SHELF_SYSTEMONE_URL` | System 1 (`Clef-2`) `/v1/systemone` URL | 未設定（`SHELF_OPENAI_URL` を共用） |
| `CLEF2_MODEL_DIR` | `logit_bias.py` CLI 用のトークナイザディレクトリ | 未設定（`--model-dir` で指定可） |
| `FFMPEG_BIN` / `FFPROBE_BIN` | H.264 MP4 出力時の `ffmpeg` / `ffprobe` パス | `PATH` から自動検出 |

### 4. テスト実行

```bash
# ユニットテストのみ（Factorio バイナリ不要・CPU のみ）
pytest -q

# Factorio 2.1 Headless 実機 E2E を含む全 92 テスト実行
FACTORIO_BIN=/path/to/factorio/bin/x64/factorio pytest -q
```

### 5. ベンチマーク・2D リプレイ生成例

```bash
# CPU のみのローカルモックサーバーで A/B ハーネスを動作確認
FACTORIO_BIN=/path/to/factorio/bin/x64/factorio \
python -m factorio_clef2.ab_bench \
  --task freeplay_smelt --seed 12345 --max-steps 20 --game-speed 4.0 \
  --policies clef2_system1,clef2_hybrid --mock-server \
  --save-trajectories-dir ./out/trajs

# 複数タスク・シードを共有推論サーバー（Continuous Batching）へ並列投入（--parallel N）
FACTORIO_BIN=/path/to/factorio/bin/x64/factorio \
SHELF_OPENAI_URL=http://127.0.0.1:8000 \
python -m factorio_clef2.ab_bench \
  --tasks freeplay_steam_lab,freeplay_red_science_auto \
  --seeds 12345,99999 --parallel 4 --game-speed 4.0 \
  --policies openai_chat --formatters diff_and_grid --memories ai_workspace \
  --candidate-constrained --enable-thinking true --presence-penalty 0.5 \
  --reasoning-close-mode soft --reserve-answer-tokens --answer-reserve-tokens 256 \
  --max-tokens 2048 --max-candidates 24 \
  --save-trajectories-dir ./out/trajs --render-replays-dir ./out/replays

# Hybrid 差し戻し条件 3 バリアント A/B 比較（Tier 4/5/6 並列実行）
FACTORIO_BIN=/path/to/factorio/bin/x64/factorio \
SHELF_SYSTEMONE_URL=http://127.0.0.1:8001 \
SHELF_OPENAI_URL=http://127.0.0.1:8000 \
python -m factorio_clef2.ab_bench \
  --tasks freeplay_steam_lab,freeplay_red_science_auto --seed 99999 \
  --variants hybrid_escalation_ablation --parallel 3 --game-speed 4.0 \
  --campaign-dir ./out/hybrid_ablation --render-replays-dir ./out/replays

# 記録した trajectory.json から 2D HTML5 リプレイ（および任意で MP4）を生成
python -m factorio_clef2.replay_renderer \
  ./out/trajs/clef2_hybrid.json \
  --html ./out/replay.html
```

---

## ライセンス

- 本リポジトリに含まれる自作コード一式（Lua Mod `factorio_clef2/mod/clef2_agent_0.1.0/`、Python ハーネス、2D リプレイレンダラ、テスト）は **MIT License**（[`LICENSE`](LICENSE)）のもとで公開しています。
- **Factorio** の本体バイナリ・ゲームアセット・公式シナリオは本リポジトリに含まれておらず、Wube Software Ltd. の利用規約（<https://factorio.com/terms-of-service>）に従います。
