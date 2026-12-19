variable "name_prefix" {
  type = string
}

variable "aws_region" {
  type = string
}

variable "enable_orchestration" {
  type    = bool
  default = false
}

variable "lambda_function_arn" {
  type    = string
  default = null
}

variable "schedule_expression" {
  description = "Weekday schedule after U.S. Treasury 4pm ET Daily Treasury Statement release."
  type        = string
  default     = "cron(0 22 ? * MON-FRI *)"
}

variable "max_psi_alarm_threshold" {
  type    = number
  default = 0.25
}

resource "aws_iam_role" "step_functions" {
  name = "${var.name_prefix}-sfn-online-loop"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action = "sts:AssumeRole"
        Effect = "Allow"
        Principal = {
          Service = "states.amazonaws.com"
        }
      }
    ]
  })
}

resource "aws_iam_role_policy" "step_functions_invoke_lambda" {
  count = var.enable_orchestration ? 1 : 0
  name  = "${var.name_prefix}-sfn-invoke-lambda"
  role  = aws_iam_role.step_functions.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["lambda:InvokeFunction"]
        Resource = [var.lambda_function_arn]
      }
    ]
  })
}

resource "aws_sfn_state_machine" "daily_online_loop" {
  count    = var.enable_orchestration ? 1 : 0
  name     = "${var.name_prefix}-daily-online-loop"
  role_arn = aws_iam_role.step_functions.arn

  definition = jsonencode({
    Comment = "Fiscast $0/mo daily online loop: ingest -> monitor drift/accuracy -> conditional retrain"
    StartAt = "IngestAndBuildFeatures"
    States = {
      IngestAndBuildFeatures = {
        Type     = "Task"
        Resource = "arn:aws:states:::lambda:invoke"
        Parameters = {
          FunctionName = var.lambda_function_arn
          Payload = {
            fiscast_task = "ingest_and_features"
          }
        }
        ResultPath = "$.ingest_result"
        Next       = "ScoreRealizedAndCheckDrift"
      }
      ScoreRealizedAndCheckDrift = {
        Type     = "Task"
        Resource = "arn:aws:states:::lambda:invoke"
        Parameters = {
          FunctionName = var.lambda_function_arn
          Payload = {
            fiscast_task = "monitor"
          }
        }
        ResultSelector = {
          "retrain_recommended.$" = "$.Payload.retrain_recommended"
          "max_psi.$"             = "$.Payload.max_psi"
          "alerts.$"              = "$.Payload.alerts"
        }
        ResultPath = "$.monitor_result"
        Next       = "CheckRetrainNeeded"
      }
      CheckRetrainNeeded = {
        Type = "Choice"
        Choices = [
          {
            Variable      = "$.monitor_result.retrain_recommended"
            BooleanEquals = true
            Next          = "RetrainAndPublishForecast"
          }
        ]
        Default = "MonitoringComplete"
      }
      RetrainAndPublishForecast = {
        Type     = "Task"
        Resource = "arn:aws:states:::lambda:invoke"
        Parameters = {
          FunctionName = var.lambda_function_arn
          Payload = {
            fiscast_task = "retrain_and_publish"
          }
        }
        ResultPath = "$.retrain_result"
        Next       = "MonitoringComplete"
      }
      MonitoringComplete = {
        Type = "Succeed"
      }
    }
  })
}

resource "aws_iam_role" "scheduler" {
  name = "${var.name_prefix}-eventbridge-scheduler"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action = "sts:AssumeRole"
        Effect = "Allow"
        Principal = {
          Service = "scheduler.amazonaws.com"
        }
      }
    ]
  })
}

resource "aws_iam_role_policy" "scheduler_start_sfn" {
  count = var.enable_orchestration ? 1 : 0
  name  = "${var.name_prefix}-scheduler-start-sfn"
  role  = aws_iam_role.scheduler.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["states:StartExecution"]
        Resource = [aws_sfn_state_machine.daily_online_loop[0].arn]
      }
    ]
  })
}

resource "aws_scheduler_schedule" "weekday_online_loop" {
  count               = var.enable_orchestration ? 1 : 0
  name                = "${var.name_prefix}-weekday-online-loop"
  schedule_expression = var.schedule_expression
  state               = "ENABLED"

  flexible_time_window {
    mode = "OFF"
  }

  target {
    arn      = aws_sfn_state_machine.daily_online_loop[0].arn
    role_arn = aws_iam_role.scheduler.arn
    input    = jsonencode({ trigger = "eventbridge-weekday-schedule" })
  }
}

resource "aws_cloudwatch_metric_alarm" "psi_drift_critical" {
  alarm_name          = "${var.name_prefix}-critical-psi-drift"
  alarm_description   = "Triggers when max PSI across U.S. Treasury tax categories exceeds critical threshold."
  comparison_operator = "GreaterThanOrEqualToThreshold"
  evaluation_periods  = 1
  metric_name         = "MaxPSI"
  namespace           = "Fiscast/Monitoring"
  period              = 86400
  statistic           = "Maximum"
  threshold           = var.max_psi_alarm_threshold
  treat_missing_data  = "notBreaching"

  dimensions = {
    Pipeline = "daily-online-loop"
  }
}

output "state_machine_arn" {
  value = var.enable_orchestration ? aws_sfn_state_machine.daily_online_loop[0].arn : null
}

output "drift_alarm_name" {
  value = aws_cloudwatch_metric_alarm.psi_drift_critical.alarm_name
}
