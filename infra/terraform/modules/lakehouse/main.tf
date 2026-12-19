variable "name_prefix" {
  type = string
}

variable "account_id" {
  type = string
}

resource "aws_s3_bucket" "lakehouse" {
  bucket = "${var.name_prefix}-lakehouse-${var.account_id}"
}

resource "aws_s3_bucket_public_access_block" "lakehouse" {
  bucket                  = aws_s3_bucket.lakehouse.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "lakehouse" {
  bucket = aws_s3_bucket.lakehouse.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "lakehouse" {
  bucket = aws_s3_bucket.lakehouse.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "lakehouse" {
  bucket = aws_s3_bucket.lakehouse.id
  rule {
    id     = "expire-noncurrent-snapshots"
    status = "Enabled"
    noncurrent_version_expiration {
      noncurrent_days = 30
    }
  }
}

resource "aws_glue_catalog_database" "lakehouse" {
  name        = replace("${var.name_prefix}_lakehouse", "-", "_")
  description = "Apache Iceberg lakehouse catalog for Fiscast U.S. Treasury forecasting."
}

output "bucket_name" {
  value = aws_s3_bucket.lakehouse.bucket
}

output "bucket_arn" {
  value = aws_s3_bucket.lakehouse.arn
}

output "glue_database_name" {
  value = aws_glue_catalog_database.lakehouse.name
}
