import sys
from rag import answer_from_docs, build_index, chunk_pages, read_pdf, search

if len(sys.argv) < 2:
    print("Usage: python test_rag.py yourfile.pdf")
    sys.exit()

path = sys.argv[1]
pages = read_pdf(path)
print("Pages with text:", len(pages))
chunks = chunk_pages(pages, path)[:60]
print("Chunks created:", len(chunks))
matrix = build_index(chunks)
print("Index shape:", matrix.shape)

question = input("Type a question about the PDF: ")
hits = search(question, chunks, matrix)
for hit in hits:
    print("score", round(hit["score"], 2), "| page", hit["page"])
print()
print(answer_from_docs(question, hits))