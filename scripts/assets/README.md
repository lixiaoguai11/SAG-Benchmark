# scripts/assets

## bge-large-en-v1.5-vocab.txt

`--chunk-policy bge-tokens-v1` 用它数 token。

- 来源：BAAI/bge-large-en-v1.5 的 `vocab.txt`（BERT WordPiece，30523 条）
- 许可：MIT
- sha256：`07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`
- 加载方式：`tokenizers.BertWordPieceTokenizer(vocab, lowercase=True, strip_accents=True)`，
  计数时 `add_special_tokens=False`，与 bge 服务端 `/tokenize` 同源。

进仓而不是引用机器上的模型目录，是为了跑分能只靠本仓文件复现；每次跑分会把这个
文件的 sha256 写进 `config.json` 的 `bge_vocab_sha256`。要换别的词表用环境变量
`SAG_BGE_VOCAB` 指向它。
