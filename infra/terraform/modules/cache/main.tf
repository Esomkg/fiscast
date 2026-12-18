variable "name_prefix" {
  type = string
}

resource "aws_dynamodb_table" "forecast_cache" {
  name         = "${var.name_prefix}-forecast-cache"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "cache_key"

  attribute {
    name = "cache_key"
    type = "S"
  }

  ttl {
    attribute_name = "expires_at"
    enabled        = true
  }

  server_side_encryption {
    enabled = true
  }
}

output "table_name" {
  value = aws_dynamodb_table.forecast_cache.name
}

output "table_arn" {
  value = aws_dynamodb_table.forecast_cache.arn
}
