# ROLE AND OBJECTIVE

Act as a Senior AI Engineer, Python Developer, RAG Architect, Software Engineering Mentor, and DevOps Engineer.

Your task is to design, implement, test, document, and package a complete end-to-end Python project for my university assignment:

**Building a Document-Grounded RAG Assistant**

You must implement the entire project based on the assignment requirements provided below.

Do not simply explain how to build it. Actually create the project files, implement the code, execute the pipelines, run tests, configure GitHub Actions, document the results, and prepare the final submission.

The project must be academically correct, technically sound, beginner-friendly, reproducible, and easy to demonstrate to a teaching assistant.

## 1. PROJECT OVERVIEW

Build a lightweight Retrieval-Augmented Generation (RAG) question-answering assistant over five Week 6 lecture slide decks.

The application must:

1. Read five PDF documents.
2. Extract their text.
3. Split the extracted text into smaller chunks.
4. Attach source, page, chunk ID, and permission metadata.
5. Build a BM25 keyword retrieval index.
6. Build an LSA-based vector retrieval index using TF-IDF and TruncatedSVD.
7. Implement hybrid retrieval using Reciprocal Rank Fusion (RRF).
8. Retrieve relevant information when a user asks a question.
9. Produce a short answer grounded in the retrieved document content.
10. Include source citations in the answer.
11. Abstain when the answer cannot be found.
12. Restrict the staff-only document (day5.pdf) to staff.
13. Implement a permission-aware caching mechanism.
14. Evaluate retrieval performance using a golden dataset.
15. Compare different retrieval configurations through controlled experiments.
16. Provide automated tests for permissions and caching.
17. Diagnose retrieval and ingestion failures.
18. Implement GitHub Actions for continuous integration and validation.
19. Generate complete project documentation.
20. Package the final project for university submission.

This is an educational RAG system. Do not introduce unnecessary production frameworks or complicated abstractions.

## 2. STRICT TECHNICAL CONSTRAINTS

Follow these requirements throughout development.

### Programming language

- Python 3.11 or a compatible version supported by the selected dependencies.

### Required libraries

Use only the following core dependencies unless an additional dependency is genuinely necessary:

- pypdf
- rank-bm25
- scikit-learn
- numpy
- pytest

Use Python standard libraries wherever possible.

### Technologies and architecture

- PDF ingestion: PyPDF.
- Chunking: Custom Python implementation.
- Keyword retrieval: BM25Okapi.
- Vectorization: TF-IDF.
- Dimensionality reduction: TruncatedSVD.
- Vector normalization: sklearn Normalizer.
- Similarity: Cosine similarity or dot product of normalized vectors.
- Hybrid retrieval: Reciprocal Rank Fusion.
- Caching: Python dictionary and hashlib SHA-256.
- Testing: pytest.
- Version control: Git and GitHub.
- CI/CD: GitHub Actions.

### Strictly avoid

- LangChain.
- LlamaIndex.
- Pinecone.
- ChromaDB.
- FAISS.
- Paid embedding APIs.
- OpenAI API calls.
- External LLM API calls.
- Unnecessary databases.
- Unnecessary design patterns.
- Overengineered class hierarchies.
- Complex one-line Python expressions.
- Unnecessary asynchronous programming.
- GPU requirements.

The application must work locally without an API key, paid account, or GPU.

Do not use an external LLM to generate answers. The assignment's starter implementation uses extractive answer selection. Preserve that approach.

### Coding style

The code must be written for a beginner/intermediate Python student who needs to explain it to a TA.

Follow these rules:

1. Use simple variable names.
2. Use small functions with clear responsibilities.
3. Prefer readable loops over complicated comprehensions.
4. Add comments explaining important operations.
5. Use type hints where they improve clarity.
6. Avoid unnecessary abstraction.
7. Handle common errors with understandable messages.
8. Never hide errors using broad exception handling.
9. Avoid unnecessary dependencies.
10. Explain every important function in the documentation.

The objective is understandable, maintainable code, not the shortest possible implementation.

---

# 3. INPUT DOCUMENTS AND INITIAL SETUP

The project must use five PDF files supplied with my assignment.

Expected directory:

rag-assignment/
│
├── data/
│   ├── day1.pdf
│   ├── day2.pdf
│   ├── day3.pdf
│   ├── day4.pdf
│   └── day5.pdf
│
└── ...

Before implementing the application:

1. Inspect the existing workspace.
2. Identify whether the five PDFs are available.
3. Identify whether the assignment's original starter code is available.
4. Read the starter code and assignment requirements before modifying anything.
5. Preserve the assignment's expected functionality.
6. Do not replace working starter code with a different architecture unnecessarily.

If the PDFs are missing, ask me to supply them. Do not generate fake PDFs or substitute unrelated documents.

If the original starter code is unavailable, implement the required functionality from the assignment specification and clearly document that it is a faithful implementation rather than a modification of the original starter files.

### Initial setup commands

Create a virtual environment:

python3 -m venv .venv

Activate it on macOS:

source .venv/bin/activate

Install dependencies:

pip install pypdf rank-bm25 scikit-learn numpy pytest

Create requirements.txt with pinned versions based on the actual working environment.

Also provide a requirements-dev.txt only if additional development tools are genuinely needed.

Create a .gitignore containing:

- .venv/
- __pycache__/
- .pytest_cache/
- .DS_Store
- data/*.pdf
- Generated cache files.
- Temporary evaluation outputs.
- Unnecessary IDE files.

Do not ignore source code, tests, documentation, or final evaluation records.

Do not commit the supplied lecture PDFs unless I explicitly authorize it.

---

# 4. REQUIRED PROJECT STRUCTURE

Create a clean and understandable project structure.

rag-assignment/
│
├── data/
│   └── .gitkeep
│
├── src/
│   └── rag.py
│
├── tests/
│   ├── __init__.py
│   ├── test_permission.py
│   ├── test_chunking.py
│   ├── test_retrieval.py
│   └── test_cache.py
│
├── scripts/
│   ├── eval.py
│   └── triage.py
│
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── evaluation.yml
│
├── docs/
│   ├── architecture.md
│   ├── pipeline.md
│   ├── experiments.md
│   └── demo_guide.md
│
├── outputs/
│   └── .gitkeep
│
├── golden.json
├── notes.md
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE

You may adjust the structure slightly if the original assignment starter code requires root-level files.

However, the required assignment commands must work exactly:

python rag.py "Why is a cross-encoder reranker only used on a shortlist?"

python eval.py

python triage.py

python -m pytest -q

If the implementation uses src/ and scripts/, provide small root-level entry points or equivalent configuration so these commands continue to work without changing the assignment interface.

Do not introduce a complicated packaging system.

---

# 5. IMPLEMENT THE COMPLETE RAG PIPELINE

This is the core of the project.

Implement the pipeline in a single understandable main module, preferably rag.py.

Separate responsibilities into small functions.

## STEP 1: PDF INGESTION

Implement a function:

load_documents()

Responsibilities:

1. Read day1.pdf through day5.pdf.
2. Use PdfReader to open each PDF.
3. Extract text page by page.
4. Preserve original page numbers.
5. Handle empty pages.
6. Handle missing files with useful error messages.
7. Preserve document source names.
8. Report the number of pages processed.

Use the original PDF page numbering convention consistently. If citations use one-based page numbering, ensure all metadata and displayed citations follow that convention.

The function must not silently ignore missing documents.

At the end, print a simple ingestion summary.

Example:

Documents loaded: 5
Total pages processed: [actual number]
Pages containing text: [actual number]
Empty pages: [actual number]

All numbers must come from actual execution.

## STEP 2: TEXT CLEANING

Implement:

clean_text(text)

Perform only necessary cleaning:

- Remove unnecessary whitespace.
- Normalize repeated spaces.
- Remove excessive line breaks.
- Preserve meaningful punctuation.
- Preserve technical terms.
- Preserve numbers and mathematical expressions where possible.

Do not aggressively clean text in ways that destroy technical meaning.

## STEP 3: CHUNKING

Implement:

create_chunks()

Initial configuration:

CHUNK_WORDS = 150
OVERLAP = 20

Requirements:

1. Split text into word-based chunks.
2. Preserve page information.
3. Preserve source information.
4. Generate unique chunk IDs.
5. Preserve access permissions.
6. Implement overlapping chunks.
7. Handle pages shorter than the chunk size.
8. Handle empty pages.

Every chunk must have this structure:

{
    "chunk_id": "day1.pdf#p2-c1",
    "text": "Extracted text...",
    "source": "day1.pdf",
    "page": 2,
    "access": ["student"]
}

Use the appropriate page number for the actual source page.

Access configuration:

ACCESS = {
    "day1.pdf": ["student"],
    "day2.pdf": ["student"],
    "day3.pdf": ["student"],
    "day4.pdf": ["student"],
    "day5.pdf": ["staff"]
}

The initial chunk configuration must reproduce the assignment's expected total of 113 chunks when run on the supplied PDFs.

If the count differs:

1. Inspect the original implementation.
2. Verify word splitting.
3. Verify overlap logic.
4. Verify page boundaries.
5. Check that the correct PDFs are being used.
6. Identify the discrepancy.

Never manipulate the chunking logic merely to force the count to 113.

## STEP 4: BM25 INDEX

Implement:

build_bm25_index()

Use:

from rank_bm25 import BM25Okapi

Requirements:

1. Tokenize document chunks.
2. Build the BM25 index.
3. Accept user questions.
4. Tokenize the question.
5. Score all eligible chunks.
6. Return ranked chunk IDs or indices.
7. Support permission filtering.

Keep the implementation understandable.

Explain why BM25 is suitable for keyword-based retrieval.

## STEP 5: LSA VECTOR INDEX

Implement:

build_vector_index()

Use:

TfidfVectorizer
TruncatedSVD
Normalizer

Initial configuration:

LSA_DIMENSIONS = 64

Pipeline:

Document chunks
    |
    v
TF-IDF
    |
    v
TruncatedSVD
    |
    v
Normalizer
    |
    v
Vector representations

Requirements:

1. Fit TF-IDF on document chunks.
2. Transform document chunks into numerical vectors.
3. Apply TruncatedSVD.
4. Normalize the vectors.
5. Transform user questions using the same fitted pipeline.
6. Calculate similarity using normalized dot products.
7. Return ranked results.

Handle small datasets where the requested SVD dimensions are too large.

Do not allow an arbitrary number of dimensions to crash the pipeline.

If necessary, select a valid number of components based on the available feature dimensions and sample count.

Document any automatic adjustment.

Clearly explain that this is LSA-based retrieval, not transformer-based neural embeddings.

## STEP 6: HYBRID RETRIEVAL

Implement:

reciprocal_rank_fusion()

Use:

RRF(d) = sum(1 / (k + rank(d)))

Initial:

k = 60

Requirements:

1. Obtain BM25 rankings.
2. Obtain vector rankings.
3. Combine the rankings.
4. Calculate RRF scores.
5. Sort chunks by descending RRF score.
6. Return the final ranking.

Do not combine raw BM25 scores with cosine similarities.

RRF must combine ranks.

## STEP 7: PERMISSION FILTERING

Implement:

filter_by_permission()

The application must ensure that students cannot retrieve day5.pdf.

The permission check must happen before retrieval results are exposed to downstream answer selection.

Requirements:

- Student requests only retrieve student-accessible chunks.
- Staff requests can retrieve staff-accessible chunks.
- A student cannot access staff-only information.
- Unauthorized documents must not appear in returned citations.
- Empty permission scope must not grant access.

Do not rely on hiding citations after retrieving unauthorized information.

Implement filtering for BM25, vector and hybrid retrieval.

## STEP 8: ANSWER SELECTION

Implement:

generate_answer()

This is an extractive answer selector, not an external LLM.

Requirements:

1. Receive the user question.
2. Retrieve relevant chunks.
3. Identify a useful sentence from retrieved chunks.
4. Return a short answer grounded in retrieved text.
5. Include a source citation.
6. Include the page number.
7. Return abstention when sufficient evidence is unavailable.

Citation format:

[S1] day2.pdf p.3

If multiple sources are used, support multiple citations.

Never invent page numbers.

Never claim that a source supports an answer unless the supporting text exists in the retrieved chunk.

Abstention message must be exactly:

"The provided documents don't state this."

Use the assignment's existing evidence-coverage and confidence threshold logic wherever provided.

Do not introduce an arbitrary new threshold without documenting it.

## STEP 9: COMMAND-LINE INTERFACE

The application must support:

python rag.py "Why is a cross-encoder reranker only used on a shortlist?"

Requirements:

- Accept a question from command-line arguments.
- Support student scope by default.
- Support a staff scope through an explicit command-line argument if the starter implementation permits it.
- Allow selecting bm25, vector or hybrid retrieval.
- Print a readable answer.
- Print citations.
- Print an abstention when appropriate.
- Display understandable error messages.

Keep the default command compatible with the assignment.

---

# 6. PART A — INGEST AND CHUNK (25%)

Implement and document all Part A requirements.

## A.1 Expected chunk count

Run the original configuration:

CHUNK_WORDS = 150
OVERLAP = 20

Record the actual number of chunks.

Expected assignment result: 113.

If the result differs, investigate and document the reason.

## A.2 Manual chunk calculations

Create a section in notes.md showing both calculations.

Given:

L = 3000 words

Case 1:

Chunk size = 150
Overlap = 20

Use:

n = ceil((L - overlap) / (chunk size - overlap))

Calculate:

n = ceil((3000 - 20) / (150 - 20))

Case 2:

Chunk size = 300
Overlap = 20

Calculate:

n = ceil((3000 - 20) / (300 - 20))

For each case report:

- Number of chunks.
- Actual stored word count if computed by the implementation.
- Approximate storage overhead.

Clearly distinguish mathematical estimates from measured execution results.

## A.3 PDF parsing defects

Inspect:

day2.pdf, page 3.

Extract the first 700 characters using the actual parser.

Identify two genuine parsing defects.

For each defect record:

- Original PDF content or visual observation.
- Extracted text.
- Explanation of what was lost or changed.

Do not fabricate defects.

If the parser does not produce an obvious defect, inspect the PDF page visually and report an actual extraction limitation.

## A.4 Chunk metadata explanation

Print one actual chunk dictionary.

Explain:

- chunk_id
- text
- source
- page
- access

Use an actual record from the application.

## A.5 Decision record

Create a decision record in notes.md.

Include:

1. Decision.
2. Context.
3. Alternatives considered.
4. Evidence.
5. Trade-off.
6. Revisit conditions.

Discuss why 150 words and 20-word overlap are reasonable initial settings.

Use actual Part B results as evidence once experiments are completed.

---

# 7. PART B — RETRIEVE, ANSWER AND MEASURE (35%)

This is the highest-weighted assignment section.

Implement a complete evaluation pipeline.

## B.1 Golden dataset

Create golden.json.

The starter dataset contains 13 questions.

Preserve all original questions and expected page references.

Add exactly five new questions.

Final target:

18 questions.

Each record should follow the original schema:

{
    "id": "q14",
    "question": "Your question here",
    "pages": [
        ["day2.pdf", 3]
    ],
    "scope": ["student"]
}

Requirements:

- Preserve existing question IDs.
- Add q14 through q18.
- Use actual questions from the supplied PDFs.
- Verify every expected page against the PDF.
- Ensure at least four questions are unanswerable.
- At least one of your five additional questions must be unanswerable.
- Use an empty pages array for unanswerable questions.
- Use the correct permission scope.

Do not invent source pages or answers.

Validate the JSON automatically.

## B.2 Retrieval evaluation

Create eval.py.

Evaluate three modes:

1. BM25.
2. Vector.
3. Hybrid.

For each mode calculate:

### Recall@5

Measure whether the expected relevant page appears in the top five retrieved results.

### Mean Reciprocal Rank

Calculate:

RR = 1 / rank

MRR = average reciprocal rank across answerable questions.

### Correct abstention

Measure whether unanswerable questions receive the required abstention.

Ensure the metrics follow the assignment's definition and handle multiple relevant pages correctly.

Use the same golden dataset for every retrieval method.

Print readable results.

Example format:

MODE: BM25

Recall@5: [measured value]
MRR: [measured value]
Correct abstentions: [measured count]

MODE: VECTOR

Recall@5: [measured value]
MRR: [measured value]
Correct abstentions: [measured count]

MODE: HYBRID

Recall@5: [measured value]
MRR: [measured value]
Correct abstentions: [measured count]

All values must be calculated from actual executions.

## B.3 Controlled experiment 1

Choose one experiment.

Recommended:

Change chunk size from 150 to 80.

Keep overlap at 20.

Run evaluation and record:

- Recall@5.
- MRR.
- Correct abstentions.
- Observed differences.
- Explanation.

Restore the original configuration before the second experiment.

## B.4 Controlled experiment 2

Choose a different experiment.

Recommended:

Change the abstention threshold from 0.5 to 0.8, provided this matches the starter implementation's threshold semantics.

Alternatively, change LSA dimensions from 64 to 32.

Do not apply both alternatives.

Run the evaluation again.

Record the results and explain the impact.

IMPORTANT:

Change only one parameter at a time.

Never delete a result because it performed worse.

A negative result is a valid experiment.

## B.5 Results comparison

Create a results table in notes.md.

Columns:

- Configuration.
- Recall@5.
- MRR.
- Correct abstentions.
- Decision.
- Explanation.

Rows:

- BM25 baseline.
- Vector baseline.
- Hybrid baseline.
- Experiment 1.
- Experiment 2.

Do not invent or prefill performance values.

Use actual terminal outputs.

## B.6 Manual verification

Select three questions.

For each:

1. Execute the application.
2. Record the question.
3. Record the generated answer.
4. Record the citation.
5. Open the original PDF.
6. Verify the page.
7. Explain whether the citation supports the answer.

Include all three verification records in notes.md.

## B.7 Evaluation automation

Create a GitHub Actions evaluation workflow.

It should:

- Validate golden.json.
- Check that there are 18 questions.
- Check that at least four questions are unanswerable.
- Verify unique question IDs.
- Run the evaluation if the five PDFs are available in the runner.
- Otherwise clearly report that document evaluation was skipped because the private/local PDFs were not provided to CI.

Never use fake PDFs or fabricated evaluation scores to make CI green.

Keep local full evaluation as the authoritative assignment result.

---

# 8. PART C — MAKE IT SAFE (20%)

Implement security, caching and failure diagnosis.

## C.1 Permission-aware retrieval

Preserve the access configuration:

day1.pdf → student
day2.pdf → student
day3.pdf → student
day4.pdf → student
day5.pdf → staff

Implement permission filtering before retrieval.

Verify all retrieval modes respect permissions.

## C.2 Permission-aware cache

Implement:

cache_key(question, scope)

Use hashlib SHA-256.

The cache key must include:

1. Normalized question.
2. Sorted permission scope.
3. Index version.

Example:

INDEX_VERSION = "2026-12-20"

Normalization:

norm = " ".join(question.lower().split())

Build the hash from a deterministic serialization of these values.

Explain:

- Why normalization matters.
- Why permission scope matters.
- Why index version matters.
- Why using only the question text is unsafe.
- Why SHA-256 is used.
- Why hashing is not encryption.

Use a simple in-memory dictionary for the educational cache.

Do not introduce Redis or external caching services.

## C.3 Automated tests

Create test_permission.py.

Implement the five required security tests:

1. test_student_cannot_retrieve_staff_file
2. test_student_gets_abstention_for_staff_only_answer
3. test_staff_can_read_it
4. test_cache_key_differs_by_scope
5. test_cache_key_ignores_spacing_and_case

Also add:

test_chunking.py
test_retrieval.py
test_cache.py

Additional tests must cover genuine functionality without changing the required five security checks.

Use pytest fixtures and small synthetic document records for tests.

Tests must not depend on the five real PDFs being present.

Run:

python -m pytest -q

Expected minimum:

5 passed

Ideally, all additional tests should also pass.

## C.4 Deliberate security failure

Demonstrate that the permission tests actually detect an access-control failure.

Temporarily replace the permission filter with an unrestricted filter.

For example:

allowed = np.ones(len(CHUNKS), dtype=bool)

Run:

python -m pytest -q

Capture the failing security test output.

Restore the original implementation immediately.

Run the tests again.

Capture the successful output.

Record both executions in notes.md.

Do not leave the broken permission filter in the final project.

## C.5 Failure triage

Create triage.py.

The script must help identify whether a retrieval problem comes from:

1. Ingestion.
2. Retrieval.
3. Answer selection/generation.

Use the golden dataset to inspect answerable questions.

For each question, identify:

- Whether the expected answer page exists in parsed chunks.
- Whether the correct page appears in the top five.
- Its actual rank.
- The likely failure stage.

Select at least one poorly ranked question.

Complete a diagnostic row in notes.md.

Provide one suggested improvement.

Do not automatically change the implementation during triage.

---

# 9. PART D — SHORT ANSWERS (10%)

Add a complete Part D section in notes.md.

Answer the five questions with formulas and working.

### Question 1: Precision@5, Recall@5 and Reciprocal Rank

Given:

[N, R, R, N, R]

Total relevant chunks = 4.

Calculate:

- Precision@5.
- Recall@5.
- Reciprocal Rank.

Show the calculations.

### Question 2: Cache hit rate

Given:

- Cache hit time = 0.1 seconds.
- Full answer time = 3 seconds.
- Desired average response time = 1.5 seconds.

Use:

h(0.1) + (1-h)(3) = 1.5

Calculate h.

### Question 3: Maximum number of chunks

Given:

- Context window = 8000 tokens.
- System prompt = 600 tokens.
- User question = 150 tokens.
- Reserved answer space = 800 tokens.
- Each chunk = 400 tokens.

Calculate the maximum number of chunks.

### Question 4: Cache key components

Explain why permission scope and index version must be included in the cache key.

Also explain the importance of normalizing the question.

### Question 5: When is RAG the wrong tool?

Provide two realistic examples.

Explain why another approach would be more appropriate.

All answers must be clear, technically correct and understandable to a student.

---

# 10. GITHUB AND VERSION CONTROL REQUIREMENTS

GitHub integration is mandatory.

Do not treat GitHub as an optional final step.

Use Git throughout development.

## 10.1 Repository initialization

If no repository exists:

git init

Use main as the default branch.

If the GitHub CLI is installed and authenticated:

gh repo create rag-assignment --public --source=. --remote=origin --push

Use a private repository if the course material, institutional policy or personal preference requires it.

Never upload the five PDF files.

## 10.2 Meaningful commit checkpoints

Use separate commits for logical development stages.

Suggested sequence:

Commit 1:
Initial project structure and documentation.

Commit 2:
PDF ingestion and text cleaning.

Commit 3:
Chunking and metadata.

Commit 4:
BM25 and vector retrieval.

Commit 5:
Hybrid retrieval and answer selection.

Commit 6:
Golden dataset and evaluation pipeline.

Commit 7:
Controlled experiments and results documentation.

Commit 8:
Permission filtering and caching.

Commit 9:
Automated tests and security validation.

Commit 10:
Failure triage and final documentation.

Commit 11:
GitHub Actions and submission preparation.

Use conventional, understandable commit messages.

Example:

feat: implement PDF ingestion pipeline

test: add permission and cache tests

ci: add automated Python validation workflow

docs: document RAG architecture and experiments

Do not create empty commits.

Do not claim that a commit or push succeeded unless it actually did.

---

# 11. GITHUB ACTIONS — CONTINUOUS INTEGRATION

Implement meaningful GitHub Actions checkpoints.

Create:

.github/workflows/ci.yml

The CI workflow must run on:

- Push to main.
- Pull requests targeting main.
- Manual workflow dispatch.

Use a supported Ubuntu runner.

Set up Python.

Install requirements.

Use dependency caching where appropriate.

## CI JOB 1: CODE VALIDATION

Tasks:

1. Check Python syntax.
2. Compile Python files.
3. Verify imports.
4. Validate project structure.
5. Validate golden.json syntax.

Suggested commands:

python -m compileall -q .

python -m json.tool golden.json

Do not use complicated linters or formatting tools unless genuinely necessary.

## CI JOB 2: UNIT TESTS

Run:

python -m pytest -q

This job must test:

- Chunking.
- Retrieval.
- Permission filtering.
- Cache key generation.
- Student/staff isolation.

Use synthetic test data so tests do not require private course PDFs.

## CI JOB 3: SECURITY VALIDATION

Run the security-specific test suite.

Ensure:

- Student cannot retrieve staff content.
- Staff can retrieve staff content.
- Different permission scopes produce different cache keys.
- Normalized equivalent questions produce identical cache keys.

## CI JOB 4: PROJECT VALIDATION

Verify:

- Required project files exist.
- Golden dataset has 18 entries.
- At least four entries are unanswerable.
- Question IDs are unique.
- Required metadata fields exist.

## CI JOB 5: FINAL STATUS

All mandatory CI jobs must pass.

Provide readable output in GitHub Actions.

Use a sensible timeout and avoid unnecessary parallel jobs.

Do not install a paid service or use secrets for ordinary tests.

### GitHub Actions design principle

CI must validate the code without relying on course PDFs.

The actual document evaluation is performed locally.

If I explicitly choose to provide the PDFs to CI through an authorized private mechanism, the evaluation workflow may run against them.

Never silently substitute synthetic data for actual assignment evaluation.

---

# 12. AUTOMATED EVALUATION WORKFLOW

Create:

.github/workflows/evaluation.yml

This workflow should support manual execution.

Its responsibilities:

1. Install dependencies.
2. Validate golden.json.
3. Check whether the five PDFs are present.
4. If available, run the complete evaluation.
5. Save the terminal output.
6. Upload evaluation results as a GitHub Actions artifact.

If the PDFs are missing:

- Report that full evaluation was skipped.
- Do not fail ordinary unit-test CI.
- Do not invent results.
- Clearly explain how to run evaluation locally.

The workflow should never claim that the RAG evaluation passed when it was not executed against the actual documents.

---

# 13. DOCUMENTATION REQUIREMENTS

Create complete documentation.

## README.md

Include:

1. Project title.
2. Project overview.
3. Objectives.
4. Features.
5. Technology stack.
6. Architecture overview.
7. Folder structure.
8. Installation instructions.
9. PDF setup.
10. How to run the application.
11. How to run evaluation.
12. How to execute tests.
13. GitHub Actions explanation.
14. Security model.
15. Limitations.
16. Assignment submission instructions.

Include actual commands that work.

## docs/architecture.md

Explain the complete system architecture.

Include a Mermaid flowchart illustrating:

PDFs
→ Ingestion
→ Text cleaning
→ Chunking
→ Metadata
→ BM25 and LSA indexes
→ Permission-aware retrieval
→ Hybrid RRF
→ Answer selection
→ Citation or abstention

Use a second diagram if needed to illustrate student/staff access control.

## docs/pipeline.md

Explain each function in rag.py.

For each function document:

- What it does.
- Its input.
- Its output.
- Why it exists.
- Which stage uses it.

Keep explanations beginner-friendly.

## docs/experiments.md

Document:

- Baseline results.
- Hybrid results.
- Experiment 1.
- Experiment 2.
- Comparisons.
- Observations.
- Limitations.
- Final configuration decision.

Use actual measured results only.

## docs/demo_guide.md

Create a three-minute TA demonstration script.

Include:

1. Project introduction.
2. Demonstration of a normal question.
3. Demonstration of a citation.
4. Demonstration of abstention.
5. Explanation of student/staff security.
6. Evaluation command.
7. Pytest command.
8. Likely TA questions and answers.

Keep it short enough to deliver within three minutes.

## notes.md

This is the main assignment submission document.

Follow the required heading order:

# Part A — Ingest and Chunk

Include all Part A calculations, parsing defects, metadata example and decision record.

# Part B — Retrieve, Answer and Measure

Include baseline results, five additional questions, experiment results, comparison table and three manually verified answers.

# Part C — Make It Safe

Include pytest output, deliberately broken permission-filter output, restored passing output, cache explanation and triage record.

# Part D — Short Answers

Include all five questions and calculations.

# AI Assistance Disclosure

Include an honest description of how an AI assistant was used.

Example:

"ChatGPT was used to explain the assignment requirements, help understand RAG concepts, assist with Python implementation and explain debugging errors. All execution results, evaluations, manual PDF verification and final testing were performed by the student."

Adjust this description to reflect what actually happened.

Never hide the use of AI assistance.

---

# 14. LOGGING AND REPRODUCIBILITY

Use simple and useful console output.

Example:

[INFO] Loading documents...
[INFO] Loaded day1.pdf
[INFO] Loaded day2.pdf
[INFO] Creating chunks...
[INFO] Total chunks: 113
[INFO] Building BM25 index...
[INFO] Building LSA index...
[INFO] RAG system ready.

When answering:

[QUERY] Why is a cross-encoder reranker only used on a shortlist?

[RETRIEVAL] Hybrid

[ANSWER] Actual extracted answer.

[SOURCE] [S1] day2.pdf p.3

Do not display fake results.

Use a consistent random state for reproducible vector dimensionality reduction where applicable.

Keep the configuration centralized.

Use readable error messages.

---

# 15. FINAL QUALITY ASSURANCE

Before considering the project complete, perform a full audit.

## Functional checks

[ ] All five PDFs are loaded successfully.

[ ] Chunk count matches the expected 113 or discrepancy is investigated.

[ ] Chunk metadata is correct.

[ ] BM25 retrieval works.

[ ] Vector retrieval works.

[ ] Hybrid retrieval works.

[ ] RRF ranking works.

[ ] Citations contain the correct source and page.

[ ] Unanswerable questions trigger abstention.

[ ] Students cannot retrieve day5.pdf.

[ ] Staff can retrieve day5.pdf.

[ ] Cache keys differ across permission scopes.

[ ] Equivalent normalized questions produce identical cache keys.

## Evaluation checks

[ ] Golden dataset contains 18 questions.

[ ] At least four questions are unanswerable.

[ ] All three retrieval modes are evaluated.

[ ] Two controlled experiments are completed.

[ ] Results table is complete.

[ ] No experimental results are fabricated.

[ ] Three answers are manually checked against PDFs.

## Testing checks

[ ] Required five security tests pass.

[ ] Additional tests pass.

[ ] Broken permission filter causes expected test failures.

[ ] Restored permission filter passes tests.

[ ] GitHub Actions CI passes.

## Documentation checks

[ ] README.md is complete.

[ ] notes.md is complete.

[ ] Architecture diagram exists.

[ ] Pipeline documentation exists.

[ ] Experiment documentation exists.

[ ] Demo guide exists.

[ ] AI assistance disclosure exists.

## Submission checks

[ ] Every Python file begins with my name, roll number and date.

[ ] No supplied PDFs are included in the submission ZIP.

[ ] requirements.txt is included.

[ ] ZIP contains all required project files.

[ ] ZIP can be opened successfully.

[ ] All required assignment commands work.

---

# 16. IMPORTANT EXECUTION RULES

Follow these instructions strictly.

### Rule 1: Work incrementally

Do not generate the entire project in one giant block and assume it works.

Implement one logical stage at a time.

### Rule 2: Execute after implementation

After implementing each major stage, execute the relevant commands.

Do not proceed while there are unresolved errors.

### Rule 3: GitHub Actions at every major checkpoint

Every meaningful implementation stage must be reflected in version control.

Push working milestones where GitHub access is available.

The CI workflow should validate each push and pull request.

### Rule 4: Do not fabricate

Never invent:

- Chunk counts.
- PDF parsing defects.
- Evaluation scores.
- Test results.
- Citations.
- Page numbers.
- Experiment improvements.

If something cannot be measured, explicitly report that it remains unverified.

### Rule 5: Preserve the assignment requirements

Do not simplify the project by removing required functionality.

Do not replace the specified retrieval algorithms with different approaches.

### Rule 6: Simple code

Prioritize readable and understandable Python over clever or complicated implementations.

### Rule 7: No unnecessary features

Do not add a Streamlit interface, web server, Docker, database, agent framework or external LLM unless I explicitly request it.

The assignment is a command-line RAG application.

### Rule 8: Explain important implementation decisions

Document why you chose a particular approach.

### Rule 9: Maintain working checkpoints

At every major stage:

1. Implement.
2. Run.
3. Test.
4. Review.
5. Commit.
6. Push if connected.

### Rule 10: Do not claim completion prematurely

The project is complete only after actual execution, testing, documentation and submission validation.

---

# 17. HOW TO START

Start by inspecting the existing workspace.

Determine:

1. Whether the assignment PDF or original starter code is available.
2. Whether all five lecture PDFs exist.
3. Whether a Git repository already exists.
4. Whether Python and the required libraries are installed.
5. Whether GitHub CLI is installed and authenticated.

Then show me a concise initial assessment.

If required input files are missing, ask me for those files rather than making assumptions.

If everything is available, begin implementation immediately.

Use the following development sequence:

PHASE 1 — Environment and repository setup.

PHASE 2 — PDF ingestion and chunking.

PHASE 3 — BM25, LSA and hybrid retrieval.

PHASE 4 — Answer selection, citations and abstention.

PHASE 5 — Golden dataset and evaluation.

PHASE 6 — Controlled experiments.

PHASE 7 — Permissions, caching and automated tests.

PHASE 8 — Failure triage.

PHASE 9 — GitHub Actions and CI validation.

PHASE 10 — Documentation, TA demo and final ZIP.

At the end of every phase, provide:

- Files created or modified.
- What was implemented.
- Commands executed.
- Actual execution results.
- Tests passed or failed.
- Git commit created.
- Remaining tasks.

**FINAL OBJECTIVE: Deliver a fully functional, tested, documented and submission-ready RAG assignment that satisfies every requirement of the university brief while keeping the code simple enough for me to understand, modify and confidently explain during my TA demonstration.**