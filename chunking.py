import re
import hashlib
from pathlib import Path
from datetime import date

import fitz  # PyMuPDF
import tiktoken
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter



DOCUMENT_DIR = Path("documents")

CHUNK_SIZE = 512
OVERLAP = 50

# Tokenizer used for fixed-size token chunking
TOKENIZER = tiktoken.get_encoding("cl100k_base")


# 1. DOCUMENT EXTRACTION

def extract_pdf(file_path):
    """
    Extract text from a PDF.
    Each PDF page is stored separately so page metadata is preserved.
    """

    pages = []

    pdf = fitz.open(file_path)

    for page_number, page in enumerate(pdf, start=1):
        text = page.get_text("text")

        if text.strip():
            pages.append({
                "text": text,
                "page": page_number
            })

    pdf.close()

    return pages


def extract_docx(file_path):
    """
    Extract text from a Word document.

    python-docx does not reliably expose rendered page numbers.
    Therefore, the entire document is treated as logical page 1.
    """

    document = Document(file_path)

    paragraphs = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if text:
            paragraphs.append(text)

    full_text = "\n".join(paragraphs)

    return [{
        "text": full_text,
        "page": 1
    }] if full_text.strip() else []


def extract_txt(file_path):
    """
    Extract text from a TXT file.

    Form-feed characters (\f) are treated as page breaks.
    If there are no form-feed characters, the file is treated
    as one logical page.
    """

    text = Path(file_path).read_text(
        encoding="utf-8",
        errors="ignore"
    )

    pages = []

    for page_number, page_text in enumerate(
        text.split("\f"), start=1
    ):
        if page_text.strip():
            pages.append({
                "text": page_text,
                "page": page_number
            })

    return pages


def extract_document(file_path):
    """
    Select the correct extraction method based on file extension.
    """

    extension = Path(file_path).suffix.lower()

    if extension == ".pdf":
        return extract_pdf(file_path)

    elif extension == ".docx":
        return extract_docx(file_path)

    elif extension == ".txt":
        return extract_txt(file_path)

    else:
        raise ValueError(
            f"Unsupported document type: {extension}"
        )


# 2. SECTION HEADING DETECTION

def detect_heading(text):
    """
    Detect a likely section heading from the chunk.

    Supports:
    - Markdown headings
    - Short uppercase headings
    """

    lines = text.splitlines()

    for line in lines:
        line = line.strip()

        if not line:
            continue

        # Markdown heading
        if line.startswith("#"):
            return line.lstrip("#").strip()

        # Short uppercase heading
        if (
            len(line) <= 100
            and line.isupper()
            and len(line.split()) <= 12
        ):
            return line

    return "General"


# 3. FIXED-SIZE TOKEN CHUNKING

def fixed_size_chunking(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=OVERLAP
):
    """
    Split text into fixed-size token chunks.

    Example:
    Chunk 1: tokens 0-511
    Chunk 2: tokens 462-973

    The overlap is 50 tokens.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be >= 0 and smaller than chunk_size"
        )

    tokens = TOKENIZER.encode(text)

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(tokens), step):

        end = start + chunk_size

        chunk_tokens = tokens[start:end]

        if not chunk_tokens:
            continue

        chunk_text = TOKENIZER.decode(chunk_tokens)

        chunks.append(chunk_text)

        if end >= len(tokens):
            break

    return chunks


# 4. SENTENCE-BASED CHUNKING

def sentence_based_chunking(
    text,
    chunk_size=CHUNK_SIZE
):
    """
    Split text at sentence boundaries.

    Sentences are combined until the token limit is reached.
    """

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text.strip()
    )

    chunks = []
    current_chunk = []

    current_tokens = 0

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        sentence_tokens = len(
            TOKENIZER.encode(sentence)
        )

        # If one sentence itself exceeds the limit,
        # split that sentence into smaller token chunks.
        if sentence_tokens > chunk_size:

            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_tokens = 0

            chunks.extend(
                fixed_size_chunking(
                    sentence,
                    chunk_size,
                    overlap=0
                )
            )

            continue

        if current_tokens + sentence_tokens > chunk_size:

            chunks.append(" ".join(current_chunk))

            current_chunk = [sentence]
            current_tokens = sentence_tokens

        else:

            current_chunk.append(sentence)
            current_tokens += sentence_tokens

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# 5. RECURSIVE CHARACTER CHUNKING

def recursive_chunking(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=OVERLAP
):
    """
    Split text using LangChain RecursiveCharacterTextSplitter.

    Important:
    This splitter uses character counts by default,
    not token counts.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    return splitter.split_text(text)


# 6. STABLE CHUNK ID GENERATION

def generate_chunk_id(source, page, content):
    """
    Generate a deterministic ID using SHA-256.

    The same source, page and content produce the same ID.
    If chunk content changes, its ID changes.
    """

    unique_text = (
        f"{source}|{page}|{content}"
    )

    return hashlib.sha256(
        unique_text.encode("utf-8")
    ).hexdigest()


# 7. METADATA CREATION

def create_metadata(
    source,
    page,
    content,
    chunk_index
):
    """
    Create metadata for every chunk.
    """

    return {
        "source": source,
        "page": page,
        "section_heading": detect_heading(content),
        "created_date": date.today().isoformat(),
        "chunk_index": chunk_index,
        "doc_type": Path(source).suffix.lower().replace(".", "")
    }


# 8. CITATION DESCRIPTION

def describe_chunk(chunk):
    """
    Return a readable citation string for a chunk.
    """

    metadata = chunk["metadata"]

    return (
        f"Source: {metadata['source']} | "
        f"Page: {metadata['page']} | "
        f"Section: {metadata['section_heading']} | "
        f"Chunk: {metadata['chunk_index']}"
    )


# 9. PROCESS ALL DOCUMENTS

def process_documents():
    """
    Read all supported documents from the documents folder.

    Creates fixed-size token chunks with metadata and stable IDs.
    """

    all_chunks = []

    supported_extensions = [
        ".pdf",
        ".docx",
        ".txt"
    ]

    files = sorted(
        file
        for file in DOCUMENT_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower() in supported_extensions
    )

    if len(files) < 5:
        raise ValueError(
            f"At least 5 documents are required. "
            f"Found only {len(files)} documents."
        )

    for file_path in files:

        print(f"\nProcessing: {file_path.name}")

        pages = extract_document(file_path)

        for page_data in pages:

            text = page_data["text"]
            page_number = page_data["page"]

            chunks = fixed_size_chunking(
                text,
                CHUNK_SIZE,
                OVERLAP
            )

            for chunk_index, content in enumerate(chunks):

                metadata = create_metadata(
                    source=file_path.name,
                    page=page_number,
                    content=content,
                    chunk_index=chunk_index
                )

                chunk_id = generate_chunk_id(
                    file_path.name,
                    page_number,
                    content
                )

                all_chunks.append({
                    "id": chunk_id,
                    "text": content,
                    "metadata": metadata
                })

    return all_chunks


# 10. COMPARE CHUNKING METHODS

def compare_chunking():
    """
    Compare fixed-size, sentence-based and recursive chunking
    for every document page.
    """

    fixed_count = 0
    sentence_count = 0
    recursive_count = 0

    for file_path in sorted(DOCUMENT_DIR.iterdir()):

        if file_path.suffix.lower() not in [
            ".pdf",
            ".docx",
            ".txt"
        ]:
            continue

        pages = extract_document(file_path)

        for page_data in pages:

            text = page_data["text"]

            fixed = fixed_size_chunking(text)
            sentence = sentence_based_chunking(text)
            recursive = recursive_chunking(text)

            fixed_count += len(fixed)
            sentence_count += len(sentence)
            recursive_count += len(recursive)

    print("\n========== CHUNKING COMPARISON ==========")

    print(f"Fixed-size token chunks : {fixed_count}")
    print(f"Sentence-based chunks   : {sentence_count}")
    print(f"Recursive chunks        : {recursive_count}")

    print("=========================================")


# 11. MAIN

if __name__ == "__main__":

    print("Starting document processing...")

    chunks = process_documents()

    print("\nTotal chunks created:", len(chunks))

    print("\n========== SAMPLE CHUNKS ==========")

    for chunk in chunks[:5]:

        print("\nChunk ID:", chunk["id"])

        print("Citation:", describe_chunk(chunk))

        print("Metadata:", chunk["metadata"])

        print("Content:")
        print(chunk["text"][:300])

        print("----------------------------------")

    compare_chunking()

    print("\nDocument processing completed!")
