output "lakehouse_s3_bucket" {
  description = "S3 bucket storing Apache Iceberg raw/silver/gold tables."
  value       = module.lakehouse.bucket_name
}

output "glue_database_name" {
  description = "AWS Glue Catalog database name for Iceberg metadata."
  value       = module.lakehouse.glue_database_name
}

output "dynamodb_cache_table" {
  description = "DynamoDB On-Demand table caching daily reconciled Treasury forecasts."
  value       = module.cache.table_name
}

output "ecr_repository_url" {
  description = "ECR repository URL for the FastAPI Lambda container image."
  value       = module.serving_lambda.ecr_repository_url
}

output "lambda_function_url" {
  description = "HTTPS Function URL for the $0-idle FastAPI serving endpoint (null until enabled)."
  value       = module.serving_lambda.function_url
}

output "online_loop_state_machine_arn" {
  description = "Step Functions ARN for the daily online scoring and drift-retrain loop."
  value       = module.orchestration.state_machine_arn
}

output "psi_drift_alarm_name" {
  description = "CloudWatch Metric Alarm name monitoring MaxPSI drift."
  value       = module.orchestration.drift_alarm_name
}
