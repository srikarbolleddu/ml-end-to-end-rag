output "api_url" {
  description = "Public demo API base URL (set as NEXT_PUBLIC_DEMO_RAG_API_URL, with /api/v1 in the portfolio)"
  value       = aws_apigatewayv2_stage.default.invoke_url
}

output "ecr_repository_url" {
  value = aws_ecr_repository.app.repository_url
}

output "lambda_function_name" {
  value = aws_lambda_function.app.function_name
}

output "deploy_role_arn" {
  description = "Put this in the repo's GitHub Actions repo variables for OIDC deploy"
  value       = aws_iam_role.deploy.arn
}

output "groq_key_parameter" {
  description = "Create this SSM SecureString (default aws/ssm key) with the Groq API key; the function reads it on cold start."
  value       = local.groq_key_parameter
}

output "docs_bucket" {
  value = aws_s3_bucket.docs.id
}
