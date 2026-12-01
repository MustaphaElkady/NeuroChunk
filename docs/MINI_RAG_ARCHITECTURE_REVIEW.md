# Mini-RAG Architecture Review

## Source inspected

The inspected source is the uploaded `src.zip` archive. It contains a real Python application under `src/`. The separately uploaded `mini-rag.zip` is an empty placeholder archive and was not used as the source.

The review covers the actual `main.py`, controllers, routes, models, configuration helper, vector database interfaces/factories/providers, LLM interfaces/factories/providers, language templates, and metrics utility.

## Observed architecture

### Application entry point

`main.py` creates a FastAPI application, installs Prometheus middleware, and initializes resources during startup:

- Async SQLAlchemy/PostgreSQL engine and session factory.
- LLM provider factory and generation/embedding clients.
- Vector database provider factory and selected vector store.
- Localized template parser.
- API routers for base, data, and NLP endpoints.

This is an application composition root: provider instances are created centrally and injected into controllers through request/application state.

### Controllers

The source includes:

- `BaseController`: common settings and project file/database path helpers.
- `ProjectController`: project directory resolution/creation.
- `DataController`: upload type/size validation and unique filename generation.
- `ProcessController`: TXT/PDF loader selection and document processing.
- `NLPController`: coordinates embeddings, vector insertion/search, prompt construction, and answer generation.

The controllers express a useful separation between HTTP route handling and domain workflows, although some controllers still own filesystem or provider-specific details.

### Routes

FastAPI routers expose data and NLP operations. Route handlers retrieve database/provider clients from the application object, instantiate models/controllers, and serialize success/error responses.

### Models and persistence

The repository includes project, asset, and chunk models, SQLAlchemy schemas, and Alembic migrations. These are persistence/application models rather than neural-network model definitions.

### Stores and providers

The vector store layer defines `VectorDBInterface` and `VectorDBProviderFactory`, with concrete Qdrant and PostgreSQL/pgvector providers.

The LLM layer defines `LLMInterface` and `LLMProviderfactory`, with OpenAI and Cohere implementations. Language-specific Arabic and English RAG prompt templates are loaded through `TemplateParser`.

### Configuration and observability

`helpers/config.py` uses Pydantic Settings and `.env` configuration. `utils/metrics.py` installs Prometheus request count and latency middleware.

## Patterns adopted in NeuroChunk

| Mini-RAG pattern | NeuroChunk adaptation | Reason |
|---|---|---|
| Central application composition | CLI entry points compose audit services and artifact providers | Reproducible command execution without an API dependency |
| Controller coordination | Keep orchestration separate from model and file operations as workflows grow | Model code should not know about paths or CLI concerns |
| Provider interfaces | Use narrow interfaces only for genuinely interchangeable embedding/model/vector backends | Replace components without overengineering |
| Provider factories | Use a small model registry/config selector for ALIF/LIF/GRU and device selection | Keep model selection out of business logic |
| Persistence models | Use explicit document/chunk/experiment records and repositories when those phases are implemented | Keep persistence out of scientific calculations |
| Config from environment | YAML config plus environment overrides for local paths and HF token | Reproducible defaults without embedding secrets |
| Language templates | Unicode-safe core pipeline and optional Arabic/English adapters/resources | Language should not be hardcoded into boundary dynamics |
| Prometheus metrics | First record experiment-level timing/memory in manifests; API metrics can be added only if an API is introduced | Research metrics differ from HTTP service metrics |

## Patterns deliberately not copied

- **Database stack as a mandatory dependency:** NeuroChunk Phase 0/1 is a local research workflow. PostgreSQL, MongoDB, migrations, and persistent application entities are unnecessary for checkpoint verification.
- **Qdrant/pgvector as initial stores:** the research baseline requires local CPU FAISS. A `VectorStore` abstraction can be added when a second backend is needed.
- **LLM generation layer:** the initial research objective is segmentation and retrieval evaluation, not answer generation.
- **Character-count splitter:** `ProcessController.prosecc_simpler_splitter` groups stripped lines by character count and resets the buffer. This is not suitable as the NeuroChunk segmentation method and does not preserve the original line/offset metadata needed for boundary evaluation.
- **Implicit path creation:** project folder helpers create directories as a side effect. Artifact audits should instead report missing paths and avoid silently creating source data.
- **Unpinned broad provider dependencies:** the Mini-RAG requirements include some unpinned provider packages. NeuroChunk pins its research environment.
- **Generic provider behavior without strict validation:** NeuroChunk validates embedding dimension, normalization, model revision, checkpoint hash, and metadata alignment at component boundaries.

## Source-level cautions observed

- `LLMInterface` declares `embed_text` twice; the second Python definition shadows the first signature.
- `TemplateParser` contains mutable/default argument patterns and a misspelled `lnaguage` attribute; NeuroChunk will use simpler explicit configuration.
- Some concrete database providers contain backend-specific workarounds and dynamic SQL construction. They are not copied into the research core.
- The source archive contains `.env`, `.env.example`, bytecode caches, and editor files. None of these are copied into NeuroChunk. Secret values are intentionally not inspected or reproduced.
- The supplied source archive does not include a visible automated test suite in its top-level file inventory; NeuroChunk adds tests around its own scientific components.

## Conclusion

The useful Mini-RAG contribution is its application organization: a composition root, route/controller separation, explicit stores/providers, and configuration-driven dependencies. NeuroChunk adopts these ideas in a smaller research-oriented design. It does not inherit Mini-RAG's database, LLM, API, or character-splitting implementation as a dependency.
