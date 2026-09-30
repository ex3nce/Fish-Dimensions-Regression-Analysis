"""Создать удобную браузерную версию учебного руководства."""
from pathlib import Path
import markdown

root = Path(__file__).resolve().parents[1]
source = (root / 'reports/defense-guide.md').read_text(encoding='utf-8')
body = markdown.markdown(source, extensions=['tables', 'fenced_code', 'toc'])
html = '''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Подготовка к защите FishGrow</title><style>body{max-width:960px;margin:32px auto;padding:0 24px;font:17px/1.65 system-ui,sans-serif;color:#18303b}h1,h2{color:#126782}h2{margin-top:2em}pre{background:#eef4f6;padding:16px;overflow:auto}code{font-size:.9em}li{margin-bottom:8px}a{color:#126782}table{border-collapse:collapse}td,th{border:1px solid #ccd6db;padding:8px}</style><body>''' + body + '</body></html>'
(root / 'reports/defense-guide.html').write_text(html, encoding='utf-8')
print('Created reports/defense-guide.html')
