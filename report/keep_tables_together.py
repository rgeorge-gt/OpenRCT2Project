"""Keep the small manuscript tables intact after rendering the Word document."""
from pathlib import Path
import sys
from docx import Document

path = Path(sys.argv[1] if len(sys.argv) > 1 else 'final_report.docx')
doc = Document(path)
for table in doc.tables:
    for row in table.rows[:-1]:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next = True
doc.save(path)
