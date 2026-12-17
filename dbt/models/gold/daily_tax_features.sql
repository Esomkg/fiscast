-- Point-in-time gold feature table for daily Treasury tax cashflow forecasting.
-- All lag and rolling window features strictly exclude the current row (PRECEDING to 1 PRECEDING)
-- to guarantee zero temporal leakage.

WITH base AS (
    SELECT
        CAST(record_date AS DATE) AS record_date,
        tax_bucket,
        transaction_type,
        CAST(amount_usd_millions AS DOUBLE) AS amount_usd_millions,
        CAST(net_cashflow_usd_millions AS DOUBLE) AS net_cashflow_usd_millions,
        CAST(record_fiscal_year AS BIGINT) AS record_fiscal_year,
        CAST(record_fiscal_quarter AS BIGINT) AS record_fiscal_quarter
    FROM {{ source('fiscast_silver', 'silver_daily_tax_cashflow') }}
),
windowed AS (
    SELECT
        record_date,
        tax_bucket,
        transaction_type,
        amount_usd_millions,
        net_cashflow_usd_millions,
        record_fiscal_year,
        record_fiscal_quarter,
        LAG(amount_usd_millions, 1) OVER (
            PARTITION BY tax_bucket, transaction_type ORDER BY record_date
        ) AS lag_1d,
        LAG(amount_usd_millions, 5) OVER (
            PARTITION BY tax_bucket, transaction_type ORDER BY record_date
        ) AS lag_5d,
        LAG(amount_usd_millions, 20) OVER (
            PARTITION BY tax_bucket, transaction_type ORDER BY record_date
        ) AS lag_20d,
        AVG(amount_usd_millions) OVER (
            PARTITION BY tax_bucket, transaction_type
            ORDER BY record_date
            ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
        ) AS rolling_mean_5d,
        STDDEV_SAMP(amount_usd_millions) OVER (
            PARTITION BY tax_bucket, transaction_type
            ORDER BY record_date
            ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
        ) AS rolling_std_5d,
        AVG(amount_usd_millions) OVER (
            PARTITION BY tax_bucket, transaction_type
            ORDER BY record_date
            ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
        ) AS rolling_mean_20d,
        STDDEV_SAMP(amount_usd_millions) OVER (
            PARTITION BY tax_bucket, transaction_type
            ORDER BY record_date
            ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
        ) AS rolling_std_20d
    FROM base
)
SELECT
    record_date,
    tax_bucket,
    transaction_type,
    amount_usd_millions,
    net_cashflow_usd_millions,
    record_fiscal_year,
    record_fiscal_quarter,
    lag_1d,
    lag_5d,
    lag_20d,
    rolling_mean_5d,
    rolling_std_5d,
    rolling_mean_20d,
    rolling_std_20d,
    CAST(EXTRACT(ISODOW FROM record_date) AS BIGINT) AS day_of_week,
    CAST(EXTRACT(DAY FROM record_date) AS BIGINT) AS day_of_month,
    CAST(EXTRACT(MONTH FROM record_date) AS BIGINT) AS month,
    CAST(EXTRACT(DAY FROM record_date) >= 25 AS BOOLEAN) AS is_month_end_window,
    CAST(
        EXTRACT(MONTH FROM record_date) IN (3, 6, 9, 12)
        AND EXTRACT(DAY FROM record_date) >= 25
        AS BOOLEAN
    ) AS is_quarter_end_window,
    CAST(
        DATEDIFF(
            'day',
            record_date,
            MAKE_DATE(CAST(EXTRACT(YEAR FROM record_date) AS INTEGER), 4, 15)
        ) AS BIGINT
    ) AS days_to_april_15,
    CAST(
        (EXTRACT(MONTH FROM record_date) IN (1, 4, 6, 9))
        AND ABS(EXTRACT(DAY FROM record_date) - 15) <= 3
        AS BOOLEAN
    ) AS is_quarterly_estimated_tax_window,
    CAST(
        EXTRACT(MONTH FROM record_date) = 9
        AND EXTRACT(DAY FROM record_date) >= 25
        AS BOOLEAN
    ) AS is_fiscal_year_end_window
FROM windowed
ORDER BY tax_bucket, transaction_type, record_date
