# infra/ — Terraform → AWS (Lambda)

Deploys as a **container-image Lambda function** behind an **API Gateway HTTP API**, plus a private **S3 bucket** for uploaded documents and an **EventBridge schedule** that deletes expired uploads every 15 minutes. Abuse ceilings: the stage throttle (5 rps, burst 3) and reserved concurrency 3. Region **us-east-2**; Terraform state lives in the shared house backend (us-east-1). **Start with `dev`**; prod only when the owner asks.

## One-time account setup (do this once, not per app)

Every app scaffolded from any of the house templates shares **one** Terraform state backend and **one** GitHub OIDC provider.

1. **Remote state backend** (S3 bucket + DynamoDB lock table):
   ```bash
   aws s3api create-bucket --bucket <your-house-terraform-state> --region us-east-1
   aws s3api put-bucket-versioning --bucket <your-house-terraform-state> --versioning-configuration Status=Enabled
   aws dynamodb create-table --table-name <your-house-terraform-locks> \
     --attribute-definitions AttributeName=LockID,AttributeType=S \
     --key-schema AttributeName=LockID,KeyType=HASH \
     --billing-mode PAY_PER_REQUEST
   ```
2. **GitHub OIDC provider**:
   ```bash
   aws iam create-open-id-connect-provider \
     --url https://token.actions.githubusercontent.com \
     --client-id-list sts.amazonaws.com \
     --thumbprint-list 6938fd4d98bab03faadb97b34396831e3780aea1
   ```
   Save the ARN — every app's `terraform.tfvars` needs it.

Skip this section entirely if you already did it for another app built from these templates — reuse the same bucket/table/provider.

## Per-app setup

1. Copy `infra/backend.hcl.example` → `infra/backend.hcl` (gitignored) and fill in the shared bucket/table.
2. Copy `infra/environments/dev.tfvars.example` → `infra/environments/dev.tfvars` and fill in `github_oidc_provider_arn` + `github_repo`.
3. Build and push the **first** image manually (Terraform can't create a Lambda function pointing at a tag that doesn't exist yet in ECR):
   ```bash
   cd infra && terraform init -backend-config=backend.hcl
   terraform apply -target=aws_ecr_repository.app -var-file=environments/dev.tfvars
   cd ..
   aws ecr get-login-password --region us-east-2 | docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-2.amazonaws.com
   # Tag must equal image_tag in dev.tfvars ("bootstrap"); tags are immutable.
   # --provenance=false: Lambda rejects the OCI image index a provenance attestation creates.
   docker build --provenance=false --platform linux/amd64 -f Dockerfile.lambda -t <ecr-repo-url>:bootstrap .
   docker push <ecr-repo-url>:bootstrap
   ```
4. Then the full apply: `terraform apply -var-file=environments/dev.tfvars`.
5. Put the `deploy_role_arn` output into the repo's GitHub Actions repo variables (e.g. `AWS_DEPLOY_ROLE_ARN`) so CI can assume it — see `.github/workflows/deploy.yml`.
6. **Groq API key (by hand, never through Terraform):** AWS Console → region us-east-2 → Systems
   Manager → Parameter Store → Create parameter. Name: the `groq_key_parameter` output
   (`/ml-end-to-end-rag/dev/groq-api-key`), tier Standard, type **SecureString** with the default
   `alias/aws/ssm` key, value: the key from console.groq.com. The function reads it on its next cold
   start; until then the LLM-based RAG types fall back to plain search, uploads can't get a test set, and answers show sources only.

## Public-demo safeguards in place

- **Throttling:** API Gateway stage limits (`throttle_rate_per_second`, `throttle_burst`) apply across all callers. The app adds a body-size cap and a per-client rate limit.
- **CORS:** restricted to `cors_allowed_origins` (the portfolio + GitHub Pages). This is a browser courtesy, not access control.
- **Runtime role:** CloudWatch Logs, `ssm:GetParameter` on the one Groq key parameter, and
  Get/Put/Delete on `docs/*` plus List on its own bucket (needed so a missing key is a 404, not a 403). Nothing else.
- **Uploads:** private bucket, public access blocked, SSE-S3, TLS-only bucket policy. The app
  refuses documents older than an hour, the 15-minute sweep deletes them, and a 1-day lifecycle
  rule is the backstop. Document ids are random UUIDv4s.
- **Deploy role** trusts only jobs in the GitHub environment named by `github_environment`
  (`dev` here); give it a required reviewer.
- Have `infra-reviewer` look at any Terraform diff before `terraform apply`.
