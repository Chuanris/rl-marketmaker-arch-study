"""Fill report_template.md with the numbers from report_numbers.py -> ../../REPORT.md, and print it to ../../REPORT.pdf with Chrome or Edge if one is installed.
Usage: python build_report.py [--no-numbers]     --no-numbers only prints the existing REPORT.md again"""
import html, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
CSS = """@page { size: Letter; margin: 20mm 19mm } body { font: 10.5pt/1.42 Cambria, Georgia, 'Times New Roman', serif; font-variant-numeric: lining-nums; color: #1f1e1b; margin: 0 }
h1, h2, h3, table { font-family: 'Segoe UI', Arial, sans-serif } h1 { font-size: 20pt; line-height: 1.25; margin: 0 0 6pt } h2 { font-size: 14pt; margin: 20pt 0 6pt } h3 { font-size: 11.5pt; margin: 14pt 0 4pt } h2, h3 { break-after: avoid }
p, ul, ol { margin: 0 0 8pt } li { margin-bottom: 3pt } a { color: #1f5fae; text-decoration: none; overflow-wrap: anywhere } img { max-width: 100%; max-height: 88mm; display: block; margin: 10pt auto 4pt }
.figure, table, pre { break-inside: avoid } .caption { font-size: 9pt; color: #55534c; margin-bottom: 12pt } .above { break-after: avoid; font-size: 9.6pt; margin: 10pt 0 4pt }
table { border-collapse: collapse; width: 100%; font-size: 8.3pt; line-height: 1.35; margin: 0 0 12pt } th { text-align: left; border-bottom: 1.2pt solid #1f1e1b; padding: 3pt 5pt; vertical-align: bottom } td { border-bottom: .5pt solid #dedbd2; padding: 3pt 5pt; vertical-align: top } td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap } th.n { white-space: normal }
code { font: 8.8pt Consolas, monospace } pre { background: #f5f4ef; padding: 7pt 9pt; margin: 0 0 9pt }"""

def inline(s):
    code = []; s = re.sub(r'`([^`]+)`', lambda m: code.append(f'<code>{html.escape(m[1])}</code>') or f'\0{len(code) - 1}\0', s); s = html.escape(s, quote=False)
    s = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', lambda m: f'<a href="{m[2] if "://" in m[2] else "https://github.com/Chuanris/rl-marketmaker-arch-study/blob/main/" + m[2]}">{m[1]}</a>', s)
    s = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', s); s = re.sub(r'\*(.+?)\*', r'<em>\1</em>', s); return re.sub('\0(\\d+)\0', lambda m: code[int(m[1])], s)

def table(rows):
    R = [[c.strip() for c in r.strip().strip('|').split('|')] for r in rows if not re.fullmatch(r'[|\s:-]+', r)]; body = R[1:]
    num = [all(re.fullmatch(r'\**[<>+\-−]?\s*[\d.,]+%?( ± [\d.]+)?( → [\d.]+ lots)?\**|', r[j]) for r in body) for j in range(len(R[0]))]
    cell = lambda t, r: ''.join(f'<{t}{" class=n" if num[j] else ""}>{inline(c)}</{t}>' for j, c in enumerate(r)); return f'<table><thead><tr>{cell("th", R[0])}</tr></thead><tbody>' + ''.join(f'<tr>{cell("td", r)}</tr>' for r in body) + '</tbody></table>'

def to_html(md):
    """Only the Markdown that the template uses: headings, paragraphs, flat lists, tables, images with a caption below, code blocks"""
    out, B = [], re.split(r'\n\s*\n', md.strip()); i = 0
    while i < len(B):
        b = B[i].strip()
        if m := re.fullmatch(r'(#{1,3}) (.+)', b): out.append(f'<h{len(m[1])}>{inline(m[2])}</h{len(m[1])}>')
        elif b.startswith('```'): out.append('<pre><code>' + html.escape('\n'.join(b.split('\n')[1:-1])) + '</code></pre>')
        elif m := re.fullmatch(r'!\[(.*?)\]\((.+?)\)', b): i += 1; out.append(f'<div class=figure><img alt="{html.escape(m[1])}" src="{(ROOT / m[2]).as_uri()}"><p class=caption>{inline(B[i].strip().strip("*"))}</p></div>')
        elif b.startswith('|'): out.append(table(b.split('\n')))
        elif re.match(r'(- |\d+\. )', b): t = 'ul' if b[0] == '-' else 'ol'; out.append(f'<{t}>' + ''.join(f'<li>{inline(re.sub(r"^(- |[0-9]+[.] )", "", x))}</li>' for x in b.split('\n')) + f'</{t}>')
        else: out.append(f'<p{" class=above" if b.startswith("**Table") else ""}>{inline(b)}</p>')
        i += 1
    return f'<!DOCTYPE html><html lang=en><meta charset=utf-8><title>Does a Transformer Make a Better Market Maker?</title><style>{CSS}</style><body>' + '\n'.join(out)

if __name__ == '__main__':
    if '--no-numbers' not in sys.argv:
        from report_numbers import numbers
        s, N = (HERE / 'report_template.md').read_text('utf8'), numbers(); used = set(re.findall(r'\{\{(\w+)', s)); assert used <= set(N), used - set(N)
        (ROOT / 'REPORT.md').write_text('<!-- Built by experiments/arch_study/build_report.py from report_template.md. Edit the template, not this file. -->\n\n' + re.sub(r'\{\{(\w+)(\|abs)?\}\}', lambda m: N[m[1]].lstrip('+-') if m[2] else N[m[1]], s), 'utf8', newline='\n'); print('wrote REPORT.md')
    md = re.sub(r'<!--.*?-->\s*', '', (ROOT / 'REPORT.md').read_text('utf8'), flags=re.S)
    exe = next((p for p in (shutil.which('google-chrome'), shutil.which('chromium'), r'C:\Program Files\Google\Chrome\Application\chrome.exe', r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome') if p and os.path.exists(p)), None)
    if not exe: sys.exit('no Chrome or Edge found: REPORT.pdf not updated')
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        page, pdf = Path(t, 'report.html'), Path(t, 'report.pdf'); page.write_text(to_html(md), 'utf8')
        subprocess.run([exe, '--headless=new', '--disable-gpu', '--no-first-run', f'--user-data-dir={t}/profile', '--no-pdf-header-footer', f'--print-to-pdf={pdf}', page.as_uri()], check=True, timeout=90, capture_output=True); shutil.copy(pdf, ROOT / 'REPORT.pdf'); print('wrote REPORT.pdf')
