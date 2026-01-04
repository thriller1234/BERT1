# BERT1

BERTを使った日本語テキスト分類の学習プロジェクトです。

## 概要

このプロジェクトは、BERT（Bidirectional Encoder Representations from Transformers）を使用して日本語テキストの分類タスクを実装したものです。Livedoorニュースコーパスを使用して、カテゴリ分類モデルの学習と推論を行います。

## 主な機能

- **テキスト分類モデルの学習**: BERTベースの日本語分類モデルの学習
- **推論と評価**: 学習済みモデルを使用したテキスト分類と精度評価
- **Attention可視化**: モデルのAttention重みをヒートマップやHTMLで可視化
- **テキスト前処理**: URL削除、絵文字削除、数字の正規化などの前処理機能

## プロジェクト構成

```
BERT1/
├── scripts/
│   ├── bert_classification_train.py    # モデル学習スクリプト
│   ├── bert_classification_inference.py # 推論・評価スクリプト
│   ├── bert_padding.py                  # Padding処理のサンプル
│   └── bert_vector.py                   # BERTベクトル取得のサンプル
├── checkpoints/                         # 学習済みモデルの保存先
├── datas/                               # データセットと出力ファイル
├── pics/                                # Attention可視化画像
└── README.md
```

## 必要な環境

- Python 3.7以上
- PyTorch
- transformers
- その他の依存関係は `requirements.txt` を参照

## セットアップ

```bash
pip install -r requirements.txt
```

## 使用方法

### モデルの学習

```bash
python scripts/bert_classification_train.py
```

### 推論と評価

```bash
python scripts/bert_classification_inference.py
```

## 使用モデル

- `cl-tohoku/bert-base-japanese-whole-word-masking`: 日本語BERTモデル

## 完成日

2025年2月28日

## ライセンス

MIT License
