import os
import sys
import unittest
from dataclasses import dataclass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
if TEST_DIR not in sys.path:
    sys.path.insert(0, TEST_DIR)

from preview_hybrid_batch import article_hit, hit_at, rrf_fuse


@dataclass
class FakeDoc:
    page_content: str
    metadata: dict


class TestPreviewHybridBatchHelpers(unittest.TestCase):
    def test_article_hit_checks_metadata_and_page_content(self):
        metadata_hit = FakeDoc(
            page_content="第十九条 又聋又哑的人或者盲人犯罪，可以从轻、减轻或者免除处罚。",
            metadata={"article_no": "第十九条", "chunk_article_end": "第十九条"},
        )
        content_hit = FakeDoc(
            page_content="第十八条 精神病人的刑事责任。\n第二十条 正当防卫。",
            metadata={"article_no": "第十八条", "chunk_article_end": "第二十一条"},
        )
        miss = FakeDoc(
            page_content="第二十一条 紧急避险。",
            metadata={"article_no": "第二十一条", "chunk_article_end": "第二十一条"},
        )

        self.assertTrue(article_hit(metadata_hit, ["第十九条"]))
        self.assertTrue(article_hit(content_hit, ["第二十条"]))
        self.assertFalse(article_hit(miss, ["第二十条"]))

    def test_hit_at_uses_only_requested_prefix(self):
        docs = [
            FakeDoc("第十六条 不可抗力。", {"article_no": "第十六条", "chunk_article_end": "第十六条"}),
            FakeDoc("第十七条 刑事责任年龄。", {"article_no": "第十七条", "chunk_article_end": "第十七条"}),
            FakeDoc("第二十条 正当防卫。", {"article_no": "第二十条", "chunk_article_end": "第二十条"}),
        ]

        self.assertFalse(hit_at(docs, ["第二十条"], 1))
        self.assertTrue(hit_at(docs, ["第二十条"], 3))

    def test_hit_at_requires_all_targets_for_multi_article_questions(self):
        docs = [
            FakeDoc("第二百六十三条 抢劫罪。", {"article_no": "第二百六十三条", "chunk_article_end": "第二百六十三条"}),
            FakeDoc("第二百六十四条 盗窃罪。", {"article_no": "第二百六十四条", "chunk_article_end": "第二百六十四条"}),
        ]

        self.assertFalse(hit_at(docs, ["第二百六十三条", "第二百六十四条"], 1))
        self.assertTrue(hit_at(docs, ["第二百六十三条", "第二百六十四条"], 2))

    def test_rrf_fuse_promotes_documents_seen_by_multiple_retrievers(self):
        shared = FakeDoc("第二十条 正当防卫。", {"article_no": "第二十条", "chunk_article_end": "第二十条"})
        vector_only = FakeDoc("第十七条 刑事责任年龄。", {"article_no": "第十七条", "chunk_article_end": "第十七条"})
        bm25_only = FakeDoc("第二十一条 紧急避险。", {"article_no": "第二十一条", "chunk_article_end": "第二十一条"})

        fused = rrf_fuse(
            ranked_lists=[[vector_only, shared], [shared, bm25_only]],
            top_k=3,
            rrf_k=60,
        )

        self.assertEqual(fused[0].metadata["article_no"], "第二十条")
        self.assertEqual(len(fused), 3)


if __name__ == "__main__":
    unittest.main()
