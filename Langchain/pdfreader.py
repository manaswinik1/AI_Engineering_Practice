from langchain_community.document_loaders import PyPDFLoader, CSVLoader, UnstructuredHTMLLoader


pages=PyPDFLoader("data/sample-local-pdf.pdf").load()
print(len(pages))
print(pages[0].metadata)
print(pages[0].page_content[:300])