variable "name_prefix" {
  type = string
}

variable "budget_limit_usd" {
  type = string
}

variable "budget_alert_email" {
  type = string
}

resource "aws_budgets_budget" "monthly_guardrail" {
  name         = "${var.name_prefix}-monthly-zero-spend-guardrail"
  budget_type  = "COST"
  limit_amount = var.budget_limit_usd
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 50
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.budget_alert_email]
  }

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = [var.budget_alert_email]
  }
}
