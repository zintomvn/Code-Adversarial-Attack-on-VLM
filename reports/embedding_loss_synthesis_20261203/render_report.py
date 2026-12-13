"""Dependency-free HTML export of the research report; no model execution."""
from pathlib import Path
import html
import re

root = Path(__file__).resolve().parent
source = root / 'REPORT_vi.md'


def inline(value):
    value = html.escape(value)
    value = re.sub(r'\[([^]]+)\]\(([^)]+)\)', r'<a href="\2">\1</a>', value)
    return re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', value)


def main():
    blocks = []
    code = []
    table = []
    fenced = False

    def flush_table():
        if not table:
            return
        blocks.append('<div class="scroll"><table>')
        for index, row in enumerate(table):
            if re.fullmatch(r'[| :\-]+', row):
                continue
            tag = 'th' if index == 0 else 'td'
            cells = row.strip('|').split('|')
            blocks.append('<tr>' + ''.join(f'<{tag}>{inline(c.strip())}</{tag}>' for c in cells) + '</tr>')
        blocks.append('</table></div>')
        table.clear()

    for line in source.read_text(encoding='utf-8').splitlines():
        if line.startswith('```'):
            flush_table()
            if fenced:
                blocks.append('<pre><code>' + html.escape('\n'.join(code)) + '</code></pre>')
                code.clear()
            fenced = not fenced
            continue
        if fenced:
            code.append(line)
        elif line.startswith('|'):
            table.append(line)
        else:
            flush_table()
            if line.startswith('#'):
                level = len(line) - len(line.lstrip('#'))
                blocks.append(f'<h{level}>' + inline(line[level:].strip()) + f'</h{level}>')
            elif line.strip():
                blocks.append('<p>' + inline(line) + '</p>')
    flush_table()
    style = 'body{font:16px/1.65 system-ui;margin:36px auto;max-width:1100px;padding:0 24px;color:#172536}h1,h2,h3{line-height:1.3}h2{margin-top:42px;border-bottom:1px solid #ccd5df;padding-bottom:9px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #cbd5df;padding:9px;text-align:left}th{background:#eaf1f7}.scroll{overflow:auto}pre{white-space:pre-wrap;background:#edf2f6;padding:18px}a{color:#12609b}@media print{body{max-width:none;margin:0}h2{break-after:avoid}tr{break-inside:avoid}}'
    document = '<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Embedding and loss synthesis</title><style>' + style + '</style><body><main>' + '\n'.join(blocks) + '</main></body></html>'
    (root / 'REPORT_vi.html').write_text(document, encoding='utf-8')


if __name__ == '__main__':
    main()
