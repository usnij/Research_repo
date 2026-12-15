import tempfile
from pathlib import Path
import unittest
from build import parse, compile_state

BLOCK = '''## 대시보드 업데이트

- 연구 묶음: sampling
- 기준일: 2026-12-14
- 상태: 검토 중
- 현재 단계: 교정 방식 재검토
- 핵심 결과: 선택 기준 미달. 전체 학습은 아직 실행하지 않았다.
- 다음 할 일: 새 교정 방식을 비교한다.
'''

class DashboardTests(unittest.TestCase):
    def test_explicit_summary(self):
        item = parse('# Title\n\n' + BLOCK + '\n## 본문\n원문', 'report/[261214]실험.md')
        self.assertEqual(item['track'], 'sampling')
        self.assertIn('아직 실행하지 않았다', item['result'])
        self.assertIn('%5B261214%5D', item['url'])
    def test_no_inference(self):
        self.assertIsNone(parse('# 실험 완료\n\n## 요약\n새 실험은 성공했다', 'report/a.md'))
    def test_examples_ignored(self):
        self.assertIsNone(parse('```md\n'+BLOCK+'```\n<!--\n'+BLOCK+'-->', 'report/a.md'))
    def test_missing_and_invalid_fields(self):
        for text in [BLOCK.replace('- 상태: 검토 중\n',''),BLOCK.replace('2026-12-14','2026-02-30'),BLOCK.replace('sampling','unknown'),BLOCK+'- 상태: 완료\n',BLOCK.replace('검토 중','성공!')]:
            with self.subTest(text=text), self.assertRaises(ValueError): parse(text,'report/a.md')
    def test_updates_are_independent_and_history_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'report').mkdir()
            for name,text in [('old.md',BLOCK),('new.md',BLOCK.replace('2026-12-14','2026-12-16').replace('교정 방식 재검토','새 방법 검증')),('stream.md',BLOCK.replace('sampling','streaming')),('plain.md','# 최근 결과\n새 보고서')]:
                (root/'report'/name).write_text(text)
            paths=['report/'+n for n in ['old.md','new.md','stream.md','plain.md']]
            state=compile_state(root,paths,'abc')
            self.assertEqual(state['tracks']['sampling']['stage'],'새 방법 검증')
            self.assertEqual(state['tracks']['streaming']['date'],'2026-12-14')
            self.assertEqual(len(state['timeline']),3)
            self.assertEqual(state['without_update'],['report/plain.md'])
            state=compile_state(root,[p for p in paths if p!='report/new.md'],'def')
            self.assertEqual(state['tracks']['sampling']['date'],'2026-12-14')
    def test_same_date_is_not_silently_guessed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'report').mkdir()
            for name in ['a.md','b.md']:(root/'report'/name).write_text(BLOCK)
            with self.assertRaises(ValueError):compile_state(root,['report/a.md','report/b.md'],'a')
    def test_only_research_records(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'report/assets').mkdir(parents=True)
            (root/'report/assets/a.md').write_text(BLOCK)
            self.assertEqual(compile_state(root,['report/assets/a.md'],'a')['timeline'],[])

if __name__=='__main__':unittest.main()
