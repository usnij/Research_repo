"""Compile explicitly authored report summaries; never infer findings from prose."""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import quote

TRACKS = {'샘플링·densification': 'sampling', '샘플링 · densification': 'sampling', 'sampling': 'sampling', '스트리밍 GS': 'streaming', 'streaming': 'streaming'}
FIELDS = {'연구 묶음': 'track', '기준일': 'date', '상태': 'status', '현재 단계': 'stage', '핵심 결과': 'result', '다음 할 일': 'next'}
STATUSES = {'진행 중', '검토 중', '보류', '완료', '초기 탐색'}
EXCLUDE = {'README.md', '리포트_작성_양식.md'}


def eligible(path):
    p = Path(path)
    parts = p.parts
    return p.suffix.lower() == '.md' and p.name not in EXCLUDE and ((parts[0] == 'Study' and len(parts) == 2) or (parts[0] == 'report' and (len(parts) == 2 or parts[1] in {'cvpr2027', 'nerf-keras'} or re.fullmatch(r'\d{4}', parts[1]))))


def without_examples(text):
    # Ignore fenced examples and HTML comments, including template snippets.
    text = re.sub(r'<!--[\s\S]*?-->', '', text)
    lines, fence = [], None
    for line in text.splitlines():
        m = re.match(r'^\s*(`{3,}|~{3,})', line)
        if m:
            mark = m[1]
            if fence is None:
                fence = mark
            elif mark[0] == fence[0] and len(mark) >= len(fence):
                fence = None
            continue
        if fence is None:
            lines.append(line)
    return '\n'.join(lines)


def parse(text, path):
    clean = without_examples(text)
    sections = re.findall(r'^## 대시보드 업데이트\s*\n(.*?)(?=^#{1,2} |\Z)', clean, flags=re.M | re.S)
    if not sections:
        return None
    if len(sections) != 1:
        raise ValueError(f'{path}: 대시보드 업데이트 섹션은 하나만 허용합니다.')
    fields = {}
    for line in sections[0].splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(r'\s*-\s+(?:\*\*)?([^:*]+)(?:\*\*)?\s*:\s*(.+?)\s*', line)
        if not m or m[1].strip() not in FIELDS:
            raise ValueError(f'{path}: 업데이트 항목은 정해진 여섯 줄을 사용하세요: {line}')
        key, value = FIELDS[m[1].strip()], m[2].strip()
        if key in fields or len(value) > 320 or not value:
            raise ValueError(f'{path}: 중복 항목 또는 너무 긴 문장: {key}')
        fields[key] = value
    if set(fields) != set(FIELDS.values()):
        raise ValueError(f'{path}: 필수 항목 누락: {set(FIELDS.values()) - set(fields)}')
    if fields['track'] not in TRACKS or fields['status'] not in STATUSES:
        raise ValueError(f'{path}: 연구 묶음 또는 상태 값이 올바르지 않습니다.')
    fields['track'] = TRACKS[fields['track']]
    try:
        if date.fromisoformat(fields['date']).isoformat() != fields['date']:
            raise ValueError()
    except ValueError:
        raise ValueError(f'{path}: 기준일은 YYYY-MM-DD 형식의 날짜여야 합니다.')
    name = Path(path).stem
    title = re.sub(r'^(?:\[[^\]]+\])+\s*', '', name).replace('_', ' ').lstrip('# ').replace('표집', '샘플링')
    return {**fields, 'title': title, 'path': path, 'url': 'https://github.com/usnij/Research_repo/blob/main/' + quote(path, safe='/'), 'sha256': hashlib.sha256(text.encode()).hexdigest()}


def compile_state(root, paths, source_commit):
    timeline, errors, report_paths, missing = [], [], [], []
    for path in sorted(paths):
        if not eligible(path):
            continue
        report_paths.append(path)
        if not path.startswith('report/'):
            continue
        try:
            raw = (root / path).read_bytes()
            item = parse(raw.decode('utf-8'), path)
            if item:
                item['git_blob_sha'] = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
                timeline.append(item)
            else:
                missing.append(path)
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError('\n'.join(errors))
    timeline.sort(key=lambda r: (r['date'], r['path']), reverse=True)
    tracks = {}
    for item in timeline:
        if item['track'] in tracks:
            if item['date'] == tracks[item['track']]['date']:
                raise ValueError(f"{item['track']}: 기준일 {item['date']}이 중복됩니다. 해당 날짜의 현황 업데이트는 한 보고서에만 남겨주세요.")
            continue
        tracks[item['track']] = item
    return {'schema_version': 1, 'source_commit': source_commit, 'tracks': tracks, 'timeline': timeline, 'report_paths': report_paths, 'without_update': missing}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path('.'))
    ap.add_argument('--output', type=Path, default=Path('dashboard/state.json'))
    args = ap.parse_args()
    paths = subprocess.check_output(['git', 'ls-files', '-z', 'report', 'Study'], cwd=args.root).decode().split('\0')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=args.root).decode().strip()
    result = compile_state(args.root, [p for p in paths if p], commit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(f"Published summaries: {len(result['timeline'])}; indexed records: {len(result['report_paths'])}; reports without update block: {len(result['without_update'])}")

if __name__ == '__main__':
    main()
