import time
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings

_docs = settings.APP_ENV != "prod"
app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json" if _docs else None,
    docs_url=f"{settings.API_V1_STR}/docs" if _docs else None,
    redoc_url=None,
)

_hits: dict[str, deque[float]] = defaultdict(deque)
UPLOAD_PATH = f"{settings.API_V1_STR}/documents"


def _client_ip(request: Request) -> str:
    # API Gateway puts the caller's address first in X-Forwarded-For.
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "?")


@app.middleware("http")
async def guard(request: Request, call_next):  # noqa: ANN001, ANN201 - Starlette signature
    """Reject oversized bodies and over-eager clients before any model work happens."""
    limit = (
        settings.MAX_UPLOAD_BYTES + 65_536
        if request.url.path.rstrip("/") == UPLOAD_PATH
        else settings.MAX_JSON_BODY_BYTES
    )
    length = request.headers.get("content-length")
    if request.method in ("POST", "PUT") and (
        length is None or not length.isdigit() or int(length) > limit
    ):
        status = 411 if length is None else 413
        return JSONResponse(
            {"detail": "Request body too large or missing a length."}, status_code=status
        )

    if request.method in ("POST", "DELETE"):
        now = time.monotonic()
        window = _hits[_client_ip(request)]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= settings.RATE_LIMIT_PER_MINUTE:
            return JSONResponse(
                {"detail": "Too many requests, please slow down."},
                status_code=429,
                headers={"Retry-After": "60"},
            )
        window.append(now)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["content-type"],
    max_age=600,
)

app.include_router(router, prefix=settings.API_V1_STR)


@app.get(f"{settings.API_V1_STR}/health", tags=["health"])
def health() -> dict[str, str]:
    return {"status": "ok"}
