data "aws_caller_identity" "current" {}

locals {
  name_prefix = "${var.project_name}-${var.environment}"
}

module "lakehouse" {
  source      = "./modules/lakehouse"
  name_prefix = local.name_prefix
  account_id  = data.aws_caller_identity.current.account_id
}

module "cache" {
  source      = "./modules/cache"
  name_prefix = local.name_prefix
}

module "serving_lambda" {
  source                 = "./modules/serving_lambda"
  name_prefix            = local.name_prefix
  aws_region             = var.aws_region
  lakehouse_bucket_name  = module.lakehouse.bucket_name
  lakehouse_bucket_arn   = module.lakehouse.bucket_arn
  glue_database_name     = module.lakehouse.glue_database_name
  dynamodb_table_name    = module.cache.table_name
  dynamodb_table_arn     = module.cache.table_arn
  lambda_image_tag       = var.lambda_image_tag
  enable_lambda_function = var.enable_lambda_function
}

module "orchestration" {
  source               = "./modules/orchestration"
  name_prefix          = local.name_prefix
  aws_region           = var.aws_region
  enable_orchestration = var.enable_lambda_function
  lambda_function_arn  = module.serving_lambda.function_arn
}

module "budget_guardrail" {
  source             = "./modules/budget_guardrail"
  name_prefix        = local.name_prefix
  budget_limit_usd   = var.budget_limit_usd
  budget_alert_email = var.budget_alert_email
}
