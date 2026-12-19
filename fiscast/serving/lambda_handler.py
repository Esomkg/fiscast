from __future__ import annotations

from mangum import Mangum

from fiscast.serving.app import app

# AWS Lambda Function URL / API Gateway HTTP API entrypoint ($0 idle cost).
handler = Mangum(app, lifespan="off")
