"""AWS Lambda entry point.

- API Gateway HTTP API (v2) events: Mangum adapts them to the FastAPI app.
- The EventBridge schedule (every 15 minutes): deletes uploads older than an hour.
"""

from typing import Any

from mangum import Mangum

from app.main import app
from app.storage import get_store

_http = Mangum(app)


def handler(event: dict[str, Any], context: Any) -> Any:
    if event.get("source") == "aws.events" or event.get("task") == "sweep":
        return {"deleted": get_store().sweep()}
    return _http(event, context)
