variable "aws_region" {
  type    = string
  default = "us-east-2"
}

variable "app_name" {
  type    = string
  default = "ml-end-to-end-rag"
}

variable "environment" {
  type        = string
  description = "dev | prod"
  default     = "dev"
}

variable "image_tag" {
  type        = string
  description = "Lambda container image tag; the Deploy workflow sets the git SHA on every push."
  default     = "latest"
}

variable "memory_size" {
  type        = number
  description = "MB. Lambda's CPU share scales with memory; embedding an uploaded document (a few hundred chunks) and building a vector index need the CPU more than the RAM."
  default     = 2048
}

variable "timeout" {
  type        = number
  description = "Seconds. Just under API Gateway's 29 s integration limit; each request is one question, and LLM indexing stops starting new batches after 14 s."
  default     = 28
}

variable "reserved_concurrency" {
  type        = number
  description = "Hard cap on simultaneous executions: the abuse ceiling behind the stage throttle (house pattern for demo stacks)."
  default     = 3
}

variable "throttle_rate_per_second" {
  type        = number
  description = "Steady-state requests/second across ALL callers (API Gateway stage throttle)."
  default     = 5
}

variable "throttle_burst" {
  type        = number
  description = "Short burst allowance above the steady rate."
  default     = 3
}

variable "doc_ttl_seconds" {
  type        = number
  description = "Uploaded documents are refused and swept after this long."
  default     = 3600
}

variable "sweep_schedule" {
  type        = string
  description = "EventBridge schedule for deleting expired uploads."
  default     = "rate(15 minutes)"
}

variable "cors_allowed_origins" {
  type        = list(string)
  description = "Browser origins allowed to call the demo API: the portfolio + this repo's GitHub Pages."
  default = [
    "https://srikarbolleddu.com",
    "https://www.srikarbolleddu.com",
    "https://srikarbolleddu.github.io",
    "https://d25jb32a4giwex.cloudfront.net", # the portfolio's dev site
    "http://localhost:3000",
    "http://localhost:5173",
  ]
}

variable "github_oidc_provider_arn" {
  type        = string
  description = "ARN of the account's GitHub OIDC provider (created once by the house bootstrap; see infra/README.md)."
}

variable "github_repo" {
  type        = string
  description = "\"owner/repo\" allowed to assume the deploy role via OIDC."
}

variable "github_environment" {
  type        = string
  description = "GitHub Actions environment whose jobs may assume the deploy role (\"dev\" or \"production\")."
  default     = "dev"
}
