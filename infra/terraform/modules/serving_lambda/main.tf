variable "name_prefix" {
  type = string
}

variable "aws_region" {
  type = string
}

variable "lakehouse_bucket_name" {
  type = string
}

variable "lakehouse_bucket_arn" {
  type = string
}

variable "glue_database_name" {
  type = string
}

variable "dynamodb_table_name" {
  type = string
}

variable "dynamodb_table_arn" {
  type = string
}

variable "lambda_image_tag" {
  type = string
}

variable "enable_lambda_function" {
  type = bool
}

resource "aws_ecr_repository" "serving" {
  name                 = "${var.name_prefix}-serving"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "serving" {
  repository = aws_ecr_repository.serving.name
  policy = jsonencode({
    rules = [
      {
        rulePriority = 1
        description  = "Expire untagged images older than 7 days without deleting tagged live Lambda images"
        selection = {
          tagStatus   = "untagged"
          countType   = "sinceImagePushed"
          countUnit   = "days"
          countNumber = 7
        }
        action = {
          type = "expire"
        }
      }
    ]
  })
}

resource "aws_iam_role" "lambda_exec" {
  name = "${var.name_prefix}-lambda-exec"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action = "sts:AssumeRole"
        Effect = "Allow"
        Principal = {
          Service = "lambda.amazonaws.com"
        }
      }
    ]
  })
}

resource "aws_iam_role_policy" "lambda_least_privilege" {
  name = "${var.name_prefix}-lambda-least-privilege"
  role = aws_iam_role.lambda_exec.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "CloudWatchLogs"
        Effect = "Allow"
        Action = [
          "logs:CreateLogGroup",
          "logs:CreateLogStream",
          "logs:PutLogEvents"
        ]
        Resource = "arn:aws:logs:${var.aws_region}:*:log-group:/aws/lambda/${var.name_prefix}-api:*"
      },
      {
        Sid    = "DynamoDBForecastCache"
        Effect = "Allow"
        Action = [
          "dynamodb:GetItem",
          "dynamodb:PutItem"
        ]
        Resource = var.dynamodb_table_arn
      },
      {
        Sid    = "LakehouseReadWrite"
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
          "s3:ListBucket"
        ]
        Resource = [
          var.lakehouse_bucket_arn,
          "${var.lakehouse_bucket_arn}/*"
        ]
      },
      {
        Sid    = "GlueCatalogAccess"
        Effect = "Allow"
        Action = [
          "glue:GetDatabase",
          "glue:CreateDatabase",
          "glue:GetTable",
          "glue:CreateTable",
          "glue:UpdateTable"
        ]
        Resource = "*"
      }
    ]
  })
}

resource "aws_cloudwatch_log_group" "lambda" {
  name              = "/aws/lambda/${var.name_prefix}-api"
  retention_in_days = 14
}

resource "aws_lambda_function" "serving_api" {
  count         = var.enable_lambda_function ? 1 : 0
  function_name = "${var.name_prefix}-api"
  role          = aws_iam_role.lambda_exec.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.serving.repository_url}:${var.lambda_image_tag}"
  memory_size   = 1024
  timeout       = 300

  environment {
    variables = {
      FISCAST_CATALOG_TYPE        = "glue"
      FISCAST_CATALOG_NAME        = var.glue_database_name
      FISCAST_WAREHOUSE_PATH      = "s3://${var.lakehouse_bucket_name}/warehouse"
      FISCAST_DYNAMODB_TABLE_NAME = var.dynamodb_table_name
      FISCAST_AWS_REGION          = var.aws_region
      FISCAST_SERVING_VARIANT     = "lambda"
    }
  }

  depends_on = [aws_cloudwatch_log_group.lambda]
}

resource "aws_lambda_function_url" "serving_api" {
  count              = var.enable_lambda_function ? 1 : 0
  function_name      = aws_lambda_function.serving_api[0].function_name
  authorization_type = "NONE"

  cors {
    allow_origins = ["*"]
    allow_methods = ["GET", "POST"]
    allow_headers = ["content-type"]
  }
}

output "ecr_repository_url" {
  value = aws_ecr_repository.serving.repository_url
}

output "function_url" {
  value = var.enable_lambda_function ? aws_lambda_function_url.serving_api[0].function_url : null
}

output "function_arn" {
  value = var.enable_lambda_function ? aws_lambda_function.serving_api[0].arn : null
}
