"""Produce an offline reading copy from saved cell outputs. Does not run code."""
from pathlib import Path
import re
from nbconvert import HTMLExporter

root = Path(__file__).resolve().parents[1]
exporter = HTMLExporter(template_name="lab")
exporter.exclude_input = True
exporter.exclude_input_prompt = True
exporter.exclude_output_prompt = True
html, _ = exporter.from_filename(str(root / "DocLens.ipynb"))
html = re.sub(r"<script\b[^>]*>.*?</script\s*>", "", html, flags=re.S | re.I)
style = """
<style>
html body.jp-Notebook {max-width:1030px; margin:0 auto; padding:30px 24px 90px;
  --jp-content-font-size1:16px; --jp-content-font-family:system-ui,sans-serif;
  --jp-content-line-height:1.56; --jp-content-font-color1:#172c42;
  --jp-content-link-color:#057568; --jp-layout-color0:#fff;}
.jp-RenderedHTMLCommon h1 {font-size:44px; color:#057568; font-weight:750;}
.jp-RenderedHTMLCommon h2 {font-size:26px; font-weight:650; margin:1.6em 0 .65em;}
.jp-RenderedHTMLCommon h3 {font-weight:650;}
.jp-RenderedHTMLCommon blockquote {background:#edf7f5; margin:24px 0; padding:16px 22px; border-color:#057568;}
.jp-RenderedHTMLCommon table {font-size:14px; margin:10px 0 20px;}
.jp-RenderedHTMLCommon table th {padding:9px 12px; background:#172c42; color:white;}
.jp-RenderedHTMLCommon table td {padding:7px 12px;}
.jp-RenderedImage img {max-width:100%; height:auto;}
.jp-OutputArea-output pre {line-height:1.55; white-space:pre-wrap; overflow-wrap:anywhere;}
.jp-Cell-outputWrapper {margin:0 4px 16px;}
.jp-RenderedHTMLCommon a {text-decoration:underline;}
@media print {.jp-OutputArea-child, table, img {break-inside:avoid} h2,h3 {break-after:avoid}}
</style>
"""
html = html.replace("</head>",style + "</head>")
out = root / "results/DocLens.html"
out.write_text(html, encoding="utf8")
print("Saved", out.name, out.stat().st_size, "bytes")
