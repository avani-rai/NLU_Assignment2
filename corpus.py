import pdfplumber

all_text = ""

pdf_files = ["regulations.pdf", "syllabus.pdf", "newsletter.pdf"]

for file in pdf_files:
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                all_text += text + "\n"

with open("raw_text.txt", "w", encoding="utf-8") as f:
    f.write(all_text)

print("Corpus created successfully!")
