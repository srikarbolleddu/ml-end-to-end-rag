from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    PROJECT_NAME: str = "End-to-end RAG lab"
    API_V1_STR: str = "/api/v1"
    APP_ENV: str = "local"
    # Browser origins allowed to call the demo API (the portfolio + this repo's GitHub Pages UI).
    # CORS is a browser courtesy, not access control -- abuse limits live below and in infra/.
    ALLOWED_ORIGINS: list[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "https://srikarbolleddu.com",
        "https://www.srikarbolleddu.com",
        "https://srikarbolleddu.github.io",
        "https://d25jb32a4giwex.cloudfront.net",  # the portfolio's dev site
    ]

    # --- Uploads: small on purpose (each one costs embedding time and LLM calls) ---
    MAX_UPLOAD_BYTES: int = 2 * 1024 * 1024
    MAX_PAGES: int = 30
    MAX_CHARS: int = 150_000
    MIN_CHARS: int = 500
    MAX_JSON_BODY_BYTES: int = 16_384
    MAX_QUESTION_CHARS: int = 500
    # Uploaded documents are deleted after this long (the API also refuses older ones).
    DOC_TTL_SECONDS: int = 3600

    # --- Storage: S3 bucket in AWS; a local directory otherwise ---
    DOCS_BUCKET: str = ""
    LOCAL_STORE_DIR: str = ".data/docs"

    # --- Retrieval defaults and ceilings ---
    DEFAULT_TOP_K: int = 4
    MAX_TOP_K: int = 10
    TESTSET_SIZE: int = 10

    # --- LLM on Groq. The key is read from this SSM SecureString parameter (see infra/README.md).
    # Answers and the utility steps (query rewriting, indexing, test sets) use gpt-oss-20b; the
    # judge uses a larger, separate model so answers aren't graded by the model that wrote them.
    # (Groq retired the Llama 3.1 8B model the utility steps used before.)
    GROQ_MODEL: str = "openai/gpt-oss-20b"
    GROQ_FAST_MODEL: str = "openai/gpt-oss-20b"
    GROQ_JUDGE_MODEL: str = "openai/gpt-oss-120b"
    # Local development only (from .env); in AWS the key comes from SSM.
    GROQ_API_KEY: SecretStr | None = None
    GROQ_API_KEY_PARAMETER: str = ""
    LLM_TIMEOUT_SECONDS: float = 12.0

    # --- Abuse ceilings (per warm instance, per UTC day). The hard limits are the API Gateway
    # throttle and reserved concurrency in infra/main.tf.
    DAILY_UPLOAD_CAP: int = 60
    DAILY_LLM_CALL_CAP: int = 900
    RATE_LIMIT_PER_MINUTE: int = 40


settings = Settings()
