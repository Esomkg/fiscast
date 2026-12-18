variable "project_name" {
  description = "Short project prefix for all AWS resources."
  type        = string
  default     = "fiscast"
}

variable "environment" {
  description = "Deployment environment (dev, staging, prod)."
  type        = string
  default     = "dev"
}

variable "aws_region" {
  description = "AWS region for the $0/mo serverless stack."
  type        = string
  default     = "us-east-1"
}

variable "lambda_image_tag" {
  description = "Container image tag in ECR for the FastAPI Lambda function."
  type        = string
  default     = "latest"
}

variable "enable_lambda_function" {
  description = "Set true once the Lambda container image has been pushed to ECR."
  type        = bool
  default     = false
}

variable "budget_limit_usd" {
  description = "Monthly AWS Budgets alert threshold in USD ($1 default zero-spend guardrail)."
  type        = string
  default     = "1.0"
}

variable "budget_alert_email" {
  description = "Email address for AWS Budgets cost alerts."
  type        = string
  default     = "alerts@example.com"
}
