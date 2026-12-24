"""Build guide-ml.html from guide.html's design + body-ml.html's Malayalam text."""
import pathlib

d = pathlib.Path(__file__).parent
en = (d / "guide.html").read_text()
head = en[:en.index("<body>")]
head = head.replace('<html lang="en">', '<html lang="ml">')
head = head.replace("<title>SARA: a student guide</title>", "<title>SARA: വിദ്യാർത്ഥി വഴികാട്ടി</title>")
head = head.replace(
    "family=Plus+Jakarta+Sans:wght@400;500;600;700;800",
    "family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Anek+Malayalam:wght@400;500;600;700;800",
)
ML_CSS = """
<style>
  /* Malayalam: Latin stays in Plus Jakarta Sans, Malayalam uses Anek Malayalam.
     Letter-spacing is reset because it breaks Malayalam conjuncts. */
  body { font-family: "Plus Jakarta Sans", "Anek Malayalam", "Malayalam Sangam MN", sans-serif; font-size: 9.6pt; line-height: 1.5; }
  h1, h2, h3, .cover h1, .stat b { letter-spacing: 0 !important; }
  h2 { font-size: 19pt; line-height: 1.25; }
  h3 { font-size: 11pt; line-height: 1.3; }
  .lede { font-size: 10.6pt; }
  .cover h1 { font-size: 34pt; line-height: 1.25; margin-top: 26mm; }
  .cover .sub { font-size: 13pt; }
  .small, .cap { font-size: 8.5pt; }
  .step h3 { font-size: 9.6pt; } .step p { font-size: 8.2pt; }
  table { font-size: 9pt; } th { font-size: 8.2pt; }
  .note { font-size: 9.1pt; }
  .steps h3 { font-size: 10.2pt; } .steps p { font-size: 9pt; }
  .stat span { font-size: 8.2pt; }
  td:first-child { white-space: normal; }
  td.mono { white-space: nowrap; }
  dl.gloss dd { font-size: 8.2pt !important; }
</style>
"""
head = head.replace("</head>", ML_CSS + "</head>")
body = (d / "body-ml.html").read_text()
(d / "guide-ml.html").write_text(head + "<body>\n" + body + "\n</body>\n</html>\n")
print("built guide-ml.html")
