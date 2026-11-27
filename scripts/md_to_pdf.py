import markdown
from xhtml2pdf import pisa

with open("writeup.md", encoding="utf-8") as f:
    md_text = f.read()

html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])

html = f"""
<html>
<head>
<style>
body {{ font-family: Helvetica, Arial, sans-serif; font-size: 11pt; }}
h1, h2, h3 {{ color: #222; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #999; padding: 4px 8px; }}
code {{ background: #f0f0f0; padding: 2px 4px; }}
</style>
</head>
<body>
{html_body}
</body>
</html>
"""

with open("writeup.pdf", "wb") as f:
    pisa.CreatePDF(html, dest=f)

print("saved writeup.pdf")
