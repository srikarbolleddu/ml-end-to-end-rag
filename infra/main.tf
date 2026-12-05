locals {
  name = "${var.app_name}-${var.environment}"
}

# --- Container registry ---

resource "aws_ecr_repository" "app" {
  name                 = local.name
  image_tag_mutability = "IMMUTABLE"
  force_delete         = var.environment != "prod"

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "app" {
  repository = aws_ecr_repository.app.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the live image plus two rollbacks (storage is the demo's main cost)"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 3
      }
      action = { type = "expire" }
    }]
  })
}

# --- Logs ---

resource "aws_cloudwatch_log_group" "app" {
  name              = "/aws/lambda/${local.name}"
  retention_in_days = 14 # a public demo: short retention keeps log storage near zero
}

# --- Lambda execution role ---
# Task-specific AWS permissions go here as named, least-privilege statements, never a wildcard.

resource "aws_iam_role" "lambda_exec" {
  name = "${local.name}-lambda-exec"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "lambda_logs" {
  name = "${local.name}-logs"
  role = aws_iam_role.lambda_exec.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
      Resource = "${aws_cloudwatch_log_group.app.arn}:*"
    }]
  })
}

# The Groq API key: a SecureString parameter the owner creates by hand in the console, so the key
# never passes through Terraform state, CI or the function's environment. Read access to exactly
# that one parameter; decryption uses the AWS-managed aws/ssm key, whose key policy already allows
# use through SSM by principals in this account (no kms:Decrypt grant needed).
locals {
  groq_key_parameter = "/${var.app_name}/${var.environment}/groq-api-key"
}

data "aws_caller_identity" "current" {}
data "aws_region" "current" {}

resource "aws_iam_role_policy" "lambda_groq_key" {
  name = "${local.name}-groq-key"
  role = aws_iam_role.lambda_exec.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = "ssm:GetParameter"
      Resource = "arn:aws:ssm:${data.aws_region.current.region}:${data.aws_caller_identity.current.account_id}:parameter${local.groq_key_parameter}"
    }]
  })
}

# --- Uploaded documents: a private bucket, one prefix per document under docs/ ---
# The app refuses documents older than doc_ttl_seconds and a scheduled sweep (below) deletes them;
# this lifecycle rule is the backstop (S3 expiry works in whole days).

resource "aws_s3_bucket" "docs" {
  bucket_prefix = "${local.name}-docs-"
  force_destroy = var.environment != "prod"
}

resource "aws_s3_bucket_public_access_block" "docs" {
  bucket                  = aws_s3_bucket.docs.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_ownership_controls" "docs" {
  bucket = aws_s3_bucket.docs.id
  rule {
    object_ownership = "BucketOwnerEnforced"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "docs" {
  bucket = aws_s3_bucket.docs.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "docs" {
  bucket = aws_s3_bucket.docs.id
  rule {
    id     = "expire-uploads"
    status = "Enabled"
    filter {
      prefix = "docs/"
    }
    expiration {
      days = 1
    }
    abort_incomplete_multipart_upload {
      days_after_initiation = 1
    }
  }
}

# Deny any request that isn't over TLS.
resource "aws_s3_bucket_policy" "docs" {
  bucket = aws_s3_bucket.docs.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "DenyInsecureTransport"
      Effect    = "Deny"
      Principal = "*"
      Action    = "s3:*"
      Resource  = [aws_s3_bucket.docs.arn, "${aws_s3_bucket.docs.arn}/*"]
      Condition = { Bool = { "aws:SecureTransport" = "false" } }
    }]
  })
  depends_on = [aws_s3_bucket_public_access_block.docs]
}

resource "aws_iam_role_policy" "lambda_docs" {
  name = "${local.name}-docs"
  role = aws_iam_role.lambda_exec.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "DocObjects"
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
        Resource = "${aws_s3_bucket.docs.arn}/docs/*"
      },
      {
        # Unconditional on purpose: without ListBucket, S3 answers GetObject on a missing key with
        # 403 instead of 404, and the app relies on 404 for cache misses and expired documents.
        # The bucket holds nothing but docs/.
        Sid      = "ListDocs"
        Effect   = "Allow"
        Action   = "s3:ListBucket"
        Resource = aws_s3_bucket.docs.arn
      },
    ]
  })
}

# --- Lambda function (container image), built from Dockerfile.lambda ---

resource "aws_lambda_function" "app" {
  function_name = local.name
  role          = aws_iam_role.lambda_exec.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.app.repository_url}:${var.image_tag}"
  memory_size   = var.memory_size
  timeout       = var.timeout

  reserved_concurrent_executions = var.reserved_concurrency

  environment {
    variables = {
      # pydantic-settings parses list values from JSON.
      ALLOWED_ORIGINS        = jsonencode(var.cors_allowed_origins)
      APP_ENV                = var.environment
      DOCS_BUCKET            = aws_s3_bucket.docs.id
      DOC_TTL_SECONDS        = tostring(var.doc_ttl_seconds)
      GROQ_API_KEY_PARAMETER = local.groq_key_parameter
    }
  }

  depends_on = [aws_cloudwatch_log_group.app]

  # After the first apply, the Deploy workflow owns the image (it pushes git-SHA tags and calls
  # update-function-code). Without this, a later `terraform apply` would roll the code back.
  lifecycle {
    ignore_changes = [image_uri]
  }
}

# --- Public HTTPS endpoint: API Gateway HTTP API (not a raw Function URL) ---
# The gateway's stage throttling is the first abuse ceiling for this public demo; reserved
# concurrency (above) is the second, so a flood can never take more than a few executions from the
# account's shared pool (raised to 1000 in 2026-11).

resource "aws_apigatewayv2_api" "http" {
  name          = local.name
  protocol_type = "HTTP"

  # A browser courtesy, not access control: the throttling below is what limits callers.
  cors_configuration {
    allow_headers = ["content-type"]
    allow_methods = ["GET", "POST", "DELETE", "OPTIONS"]
    allow_origins = var.cors_allowed_origins
    max_age       = 600
  }
}

resource "aws_apigatewayv2_integration" "lambda" {
  api_id                 = aws_apigatewayv2_api.http.id
  integration_type       = "AWS_PROXY"
  integration_uri        = aws_lambda_function.app.invoke_arn
  payload_format_version = "2.0"
  timeout_milliseconds   = var.timeout * 1000
}

# Catch-all route: FastAPI does the real method/path dispatch and validation.
resource "aws_apigatewayv2_route" "default" {
  api_id    = aws_apigatewayv2_api.http.id
  route_key = "$default"
  target    = "integrations/${aws_apigatewayv2_integration.lambda.id}"
}

resource "aws_apigatewayv2_stage" "default" {
  api_id      = aws_apigatewayv2_api.http.id
  name        = "$default"
  auto_deploy = true

  default_route_settings {
    throttling_rate_limit  = var.throttle_rate_per_second
    throttling_burst_limit = var.throttle_burst
  }
}

resource "aws_lambda_permission" "api" {
  statement_id  = "AllowExecutionFromAPIGateway"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.app.function_name
  principal     = "apigateway.amazonaws.com"
  source_arn    = "${aws_apigatewayv2_api.http.execution_arn}/*/*"
}

# --- Scheduled sweep: delete uploads older than doc_ttl_seconds ---

resource "aws_cloudwatch_event_rule" "sweep" {
  name                = "${local.name}-sweep"
  description         = "Delete expired uploaded documents"
  schedule_expression = var.sweep_schedule
}

resource "aws_cloudwatch_event_target" "sweep" {
  rule  = aws_cloudwatch_event_rule.sweep.name
  arn   = aws_lambda_function.app.arn
  input = jsonencode({ task = "sweep" })
}

resource "aws_lambda_permission" "sweep" {
  statement_id  = "AllowExecutionFromEventBridge"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.app.function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.sweep.arn
}
