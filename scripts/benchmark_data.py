"""Load a dataset's question file ``<name>.json`` and corpus file ``<name>_corpus.json``.

Question files come in three shapes: the converted format, where every row already has
``id``, ``question`` and ``gold_docs`` (multidoc2dial, conditionalqa, mtrag_cloud,
naturalquestions and the limit_* datasets); the upstream HippoRAG 2 files for musique,
2wikimultihopqa and hotpotqa, whose gold passages are derived from the supporting
paragraphs; and the crud_* files, whose gold passages are kept for reference only.
"""

import json
from pathlib import Path

from sample_identity import index_unique_records


class DatasetLoader:
    def __init__(self, name, directory):
        self.name = name
        self.samples_path = Path(directory) / f"{name}.json"
        self.corpus_path = Path(directory) / f"{name}_corpus.json"

    def validate_source_pair(self):
        for path in (self.samples_path, self.corpus_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing dataset source: {path}")

    def load_corpus(self):
        return json.loads(self.corpus_path.read_text())

    def load_samples(self):
        return json.loads(self.samples_path.read_text())

    def get_docs(self):
        return list(
            dict.fromkeys(
                f"{row['title'].strip()}\n{row['text']}" for row in self.load_corpus()
            )
        )

    def get_question_records(self):
        samples = self.load_samples()
        if samples and "question" in samples[0] and "gold_docs" in samples[0]:
            records = []
            for sample in samples:
                record = {
                    "id": sample["id"],
                    "question": sample["question"].strip(),
                    "gold_docs": list(dict.fromkeys(sample["gold_docs"])),
                }
                if "gold_ids" in sample:
                    record["gold_ids"] = sample["gold_ids"]
                if "question_type" in sample:
                    record["question_type"] = sample["question_type"]
                records.append(record)
            index_unique_records(records, "id", f"{self.name} questions")
            return records
        records = []
        for sample in samples:
            if self.name.startswith("crud_"):
                records.append(self._crud_record(sample))
                continue
            if self.name == "musique":
                gold = [
                    f"{p['title']}\n{p.get('paragraph_text') or p.get('text') or ''}"
                    for p in sample["paragraphs"]
                    if p["is_supporting"]
                ]
            else:
                titles = {fact[0] for fact in sample["supporting_facts"]}
                separator = "" if self.name == "hotpotqa" else " "
                gold = [
                    f"{title}\n{separator.join(sentences)}"
                    for title, sentences in sample["context"]
                    if title in titles
                ]
            records.append(
                {
                    "id": sample.get("_id", sample.get("id")),
                    "question": sample["question"].strip(),
                    "gold_docs": list(dict.fromkeys(gold)),
                }
            )
            if self.name == "musique":
                # agentic 中途答案（final.answer）离线评分用；不影响 gold_docs/recall。
                records[-1]["gold_answers"] = list(
                    dict.fromkeys(
                        [sample["answer"], *sample.get("answer_aliases", [])]
                    )
                )
        index_unique_records(records, "id", f"{self.name} questions")
        return records

    @staticmethod
    def _crud_record(sample):
        """CRUD 的 gold 段只留作参考，评分走 LLM judge（见 run_crud_judge.py）。

        gold_docs 的标题是字面量 news1/news2/news3，与语料里的时间戳标题对不上，
        所以 recall 在 CRUD 上算不出有意义的数；judge 要的是 gold_answer 和
        gold_evidence。answer 是单元素列表，取首元素；不把字符串当列表取下标。
        """
        answer = sample["answer"]
        gold = [f"{p['title']}\n{p['paragraph_text']}" for p in sample["paragraphs"]]
        return {
            "id": sample["id"],
            "question": sample["question"].strip(),
            "gold_docs": list(dict.fromkeys(gold)),
            "gold_answer": answer[0] if isinstance(answer, list) else answer,
            "gold_evidence": [p["paragraph_text"] for p in sample["paragraphs"]],
        }
