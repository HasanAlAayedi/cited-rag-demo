"""Create the sample PDF and Word file, so the demo covers every file type."""
from pathlib import Path

import docx
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "samples"

WARRANTY = [
    [("Furniture warranty", None),
     ("What is covered", "Harbor &amp; Pine covers furniture against defects in materials and workmanship. Wood frames are covered for 10 years. Cushions, upholstery and springs are covered for 3 years. Drawer slides, hinges and other hardware are covered for 5 years."),
     ("Who is covered", "The warranty covers the original buyer at the original delivery address. It does not transfer if the furniture is sold or given away.")],
    [("What is not covered", "The warranty does not cover normal wear, fading from sunlight, stains, pet damage, or damage from moving the furniture. Using the furniture in a business, such as a cafe or a rental property, ends the warranty."),
     ("Floor models", "Floor models are sold as is and are covered for 90 days only.")],
    [("How to make a claim", "Email a photo of the problem, a photo of the label under the furniture, and your order number. We reply within 3 business days. If the claim is approved, we choose whether to repair the item, replace the part, or replace the whole item."),
     ("Repair visits", "Repair visits are free in the first 2 years. After 2 years, each visit costs $60, and parts under warranty stay free.")],
]
styles = getSampleStyleSheet()
story = []
for number, page in enumerate(WARRANTY):
    if number:
        story.append(PageBreak())
    for title, body in page:
        story.append(Paragraph(title, styles["Heading2" if body else "Title"]))
        if body:
            story += [Paragraph(body, styles["BodyText"]), Spacer(1, 14)]
SimpleDocTemplate(str(OUT / "furniture-warranty.pdf"), pagesize=letter, title="Furniture warranty").build(story)

handbook = docx.Document()
handbook.add_heading("Staff handbook", 0)
for title, body in [
    ("Paid time off", "Full-time staff earn 15 days of paid time off each year. Up to 5 unused days carry over into the next year. Ask your manager at least 2 weeks before you want to take time off."),
    ("Sick days", "Everyone gets 6 paid sick days each year. Sick days do not carry over. After 3 sick days in a row, bring a doctor's note."),
    ("Store discount", "Staff get 30% off regular-priced items and 10% off clearance. The discount covers you and one person you live with."),
]:
    handbook.add_heading(title, 1)
    handbook.add_paragraph(body)
handbook.add_heading("Holiday hours", 1)
table = handbook.add_table(rows=1, cols=2)
table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Holiday", "Store hours"
for day, hours in [("Thanksgiving Day", "Closed"), ("Christmas Eve", "9 a.m. to 3 p.m."), ("Christmas Day", "Closed"), ("New Year's Day", "11 a.m. to 5 p.m.")]:
    row = table.add_row().cells
    row[0].text, row[1].text = day, hours
handbook.save(OUT / "staff-handbook.docx")
