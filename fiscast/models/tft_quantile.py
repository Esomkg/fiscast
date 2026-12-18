from __future__ import annotations

import io
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay
from torch import nn

from fiscast.models.baselines import QuantileForecast, SeasonalNaiveQuantileModel

US_TREASURY_BDAY = CustomBusinessDay(calendar=USFederalHolidayCalendar())

CALENDAR_FEATURE_NAMES: tuple[str, ...] = (
    "dow_sin",
    "dow_cos",
    "dom_scaled",
    "month_sin",
    "month_cos",
    "is_month_end_window",
    "is_quarter_end_window",
    "days_to_april_15_scaled",
    "is_quarterly_estimated_tax_window",
    "is_mid_month_window",
)

ENCODER_FEATURE_NAMES: tuple[str, ...] = ("scaled_amount", *CALENDAR_FEATURE_NAMES)


def _calendar_feature_matrix(dates: pd.DatetimeIndex) -> np.ndarray:
    """Build deterministic, known-in-advance U.S. federal tax-calendar features."""
    rows: list[list[float]] = []
    for dt in dates:
        dow = float(dt.dayofweek)
        day = float(dt.day)
        month = float(dt.month)
        apr15 = pd.Timestamp(year=dt.year, month=4, day=15)
        days_to_apr15 = float((apr15 - dt).days)
        rows.append(
            [
                float(np.sin(2.0 * np.pi * dow / 5.0)),
                float(np.cos(2.0 * np.pi * dow / 5.0)),
                (day - 15.5) / 15.5,
                float(np.sin(2.0 * np.pi * month / 12.0)),
                float(np.cos(2.0 * np.pi * month / 12.0)),
                1.0 if day >= 26 else 0.0,
                1.0 if (dt.month in (3, 6, 9, 12) and day >= 24) else 0.0,
                float(np.clip(days_to_apr15 / 180.0, -1.0, 1.0)),
                1.0 if (dt.month in (1, 4, 6, 9) and 10 <= day <= 18) else 0.0,
                1.0 if 13 <= day <= 16 else 0.0,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


class GatedResidualNetwork(nn.Module):
    """Gated Residual Network (GRN) from the Temporal Fusion Transformer architecture."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        out_dim = output_dim or hidden_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(hidden_dim, out_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.glu = nn.GLU(dim=-1)
        self.skip = nn.Linear(input_dim, out_dim) if input_dim != out_dim else nn.Identity()
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        h = self.elu(self.fc1(x))
        h = self.dropout(self.fc2(h))
        h = self.glu(h)
        return self.norm(residual + h)


class VariableSelectionNetwork(nn.Module):
    """Per-timestep Variable Selection Network producing interpretable softmax feature weights."""

    def __init__(self, num_vars: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_vars = num_vars
        self.hidden_dim = hidden_dim
        self.var_grns = nn.ModuleList(
            [GatedResidualNetwork(1, hidden_dim, hidden_dim, dropout) for _ in range(num_vars)]
        )
        self.weight_grn = GatedResidualNetwork(num_vars, hidden_dim, num_vars, dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, seq_len, num_vars)
        weights = torch.softmax(self.weight_grn(x), dim=-1)  # (batch, seq_len, num_vars)
        transformed = torch.stack(
            [grn(x[..., i : i + 1]) for i, grn in enumerate(self.var_grns)],
            dim=-2,
        )  # (batch, seq_len, num_vars, hidden_dim)
        combined = torch.sum(weights.unsqueeze(-1) * transformed, dim=-2)
        return combined, weights


class _TemporalFusionTransformer(nn.Module):
    """Compact PyTorch Temporal Fusion Transformer with multi-horizon P10/P50/P90 output head."""

    def __init__(
        self,
        encoder_vars: int,
        decoder_vars: int,
        hidden_size: int = 32,
        attention_heads: int = 4,
        dropout: float = 0.1,
        num_quantiles: int = 3,
    ) -> None:
        super().__init__()
        self.enc_vsn = VariableSelectionNetwork(encoder_vars, hidden_size, dropout)
        self.dec_vsn = VariableSelectionNetwork(decoder_vars, hidden_size, dropout)
        self.enc_lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.dec_lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.lstm_gate = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GLU(dim=-1),
        )
        self.lstm_norm = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(hidden_size)
        self.post_grn = GatedResidualNetwork(hidden_size, hidden_size, hidden_size, dropout)
        self.quantile_head = nn.Linear(hidden_size, num_quantiles)

    def forward(
        self,
        enc_x: torch.Tensor,
        dec_x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        enc_emb, enc_weights = self.enc_vsn(enc_x)
        dec_emb, _ = self.dec_vsn(dec_x)

        enc_lstm_out, (h_n, c_n) = self.enc_lstm(enc_emb)
        dec_lstm_out, _ = self.dec_lstm(dec_emb, (h_n, c_n))

        temporal_emb = torch.cat([enc_emb, dec_emb], dim=1)
        lstm_seq = torch.cat([enc_lstm_out, dec_lstm_out], dim=1)
        enriched = self.lstm_norm(temporal_emb + self.lstm_gate(lstm_seq))

        seq_len = enriched.size(1)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=enriched.device, dtype=torch.bool),
            diagonal=1,
        )
        attn_out, _ = self.attn(
            enriched,
            enriched,
            enriched,
            attn_mask=causal_mask,
            need_weights=False,
        )
        fused = self.attn_norm(enriched + attn_out)
        fused = self.post_grn(fused)

        horizon = dec_x.size(1)
        decoder_fused = fused[:, -horizon:, :]
        quantiles = self.quantile_head(decoder_fused)  # (batch, horizon, num_quantiles)
        return quantiles, enc_weights


def _quantile_pinball_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    quantiles: tuple[float, float, float],
) -> torch.Tensor:
    q = torch.tensor(quantiles, dtype=preds.dtype, device=preds.device).view(1, 1, -1)
    diff = targets.unsqueeze(-1) - preds
    loss = torch.maximum(q * diff, (q - 1.0) * diff)
    return loss.mean()


@dataclass
class TFTQuantileConfig:
    max_horizon: int = 5
    encoder_length: int = 15
    hidden_size: int = 32
    attention_heads: int = 4
    dropout: float = 0.1
    epochs: int = 40
    learning_rate: float = 5e-3
    batch_size: int = 32
    random_state: int = 42
    quantiles: tuple[float, float, float] = (0.1, 0.5, 0.9)


class TFTQuantileModel:
    """PyTorch Temporal Fusion Transformer probabilistic forecaster (P10/P50/P90)."""

    def __init__(self, config: TFTQuantileConfig | None = None) -> None:
        self.config = config or TFTQuantileConfig()
        self._net: _TemporalFusionTransformer | None = None
        self._fallback: SeasonalNaiveQuantileModel | None = None
        self._history_y: np.ndarray | None = None
        self._history_dates: pd.DatetimeIndex | None = None
        self._mean: float = 0.0
        self._std: float = 1.0
        self._eff_encoder_len: int = self.config.encoder_length
        self._eff_horizon: int = self.config.max_horizon
        self._feature_importances: dict[str, float] = {}

    def fit(
        self,
        y: np.ndarray,
        dates: pd.DatetimeIndex | np.ndarray | None = None,
    ) -> TFTQuantileModel:
        arr = np.asarray(y, dtype=float)
        if arr.size == 0:
            raise ValueError("Cannot fit TFTQuantileModel on empty series")

        if dates is None:
            dt_index = pd.date_range("2025-01-02", periods=arr.size, freq=US_TREASURY_BDAY)
        else:
            dt_index = pd.DatetimeIndex(pd.to_datetime(dates))
            if dt_index.size != arr.size:
                raise ValueError("dates length must match y length")

        self._history_y = arr.copy()
        self._history_dates = dt_index

        self._mean = float(np.mean(arr))
        raw_std = float(np.std(arr))
        self._std = raw_std if raw_std > 1e-6 else 1.0
        scaled_y = ((arr - self._mean) / self._std).astype(np.float32)

        cal = _calendar_feature_matrix(dt_index)
        horizon = self.config.max_horizon
        eff_enc = min(self.config.encoder_length, max(3, arr.size - horizon - 2))

        if arr.size < eff_enc + horizon + 2:
            self._net = None
            self._fallback = SeasonalNaiveQuantileModel(season_length=5).fit(arr)
            self._feature_importances = {
                name: round(1.0 / len(ENCODER_FEATURE_NAMES), 6)
                for name in ENCODER_FEATURE_NAMES
            }
            return self

        self._eff_encoder_len = eff_enc
        self._eff_horizon = horizon
        self._fallback = None

        enc_windows: list[np.ndarray] = []
        dec_windows: list[np.ndarray] = []
        targets: list[np.ndarray] = []

        for end_idx in range(eff_enc, arr.size - horizon + 1):
            start_idx = end_idx - eff_enc
            enc_y = scaled_y[start_idx:end_idx, None]
            enc_cal = cal[start_idx:end_idx]
            enc_windows.append(np.concatenate([enc_y, enc_cal], axis=1))
            dec_windows.append(cal[end_idx : end_idx + horizon])
            targets.append(scaled_y[end_idx : end_idx + horizon])

        enc_tensor = torch.tensor(np.asarray(enc_windows), dtype=torch.float32)
        dec_tensor = torch.tensor(np.asarray(dec_windows), dtype=torch.float32)
        tgt_tensor = torch.tensor(np.asarray(targets), dtype=torch.float32)

        torch.manual_seed(self.config.random_state)
        net = _TemporalFusionTransformer(
            encoder_vars=enc_tensor.size(-1),
            decoder_vars=dec_tensor.size(-1),
            hidden_size=self.config.hidden_size,
            attention_heads=self.config.attention_heads,
            dropout=self.config.dropout,
            num_quantiles=len(self.config.quantiles),
        )
        optimizer = torch.optim.Adam(net.parameters(), lr=self.config.learning_rate)

        n_samples = enc_tensor.size(0)
        batch_size = min(self.config.batch_size, n_samples)
        gen = torch.Generator().manual_seed(self.config.random_state)

        net.train()
        for _ in range(self.config.epochs):
            perm = torch.randperm(n_samples, generator=gen)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad()
                preds, _ = net(enc_tensor[idx], dec_tensor[idx])
                loss = _quantile_pinball_loss(preds, tgt_tensor[idx], self.config.quantiles)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                optimizer.step()

        net.eval()
        with torch.no_grad():
            _, enc_weights = net(enc_tensor, dec_tensor)
            mean_weights = enc_weights.mean(dim=(0, 1)).cpu().numpy()
        self._feature_importances = {
            name: round(float(w), 6)
            for name, w in zip(ENCODER_FEATURE_NAMES, mean_weights, strict=True)
        }
        self._net = net
        return self

    def predict(
        self,
        horizon: int,
        future_dates: pd.DatetimeIndex | np.ndarray | None = None,
    ) -> QuantileForecast:
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if self._history_y is None or self._history_dates is None:
            raise RuntimeError("Model must be fit before calling predict()")
        if self._fallback is not None or self._net is None:
            assert self._fallback is not None
            return self._fallback.predict(horizon)

        if future_dates is None:
            last_dt = self._history_dates[-1]
            f_dates = pd.date_range(
                last_dt + US_TREASURY_BDAY, periods=horizon, freq=US_TREASURY_BDAY
            )
        else:
            f_dates = pd.DatetimeIndex(pd.to_datetime(future_dates))
            if f_dates.size != horizon:
                raise ValueError("future_dates length must equal horizon")

        scaled_hist = ((self._history_y[-self._eff_encoder_len :] - self._mean) / self._std).astype(
            np.float32
        )
        enc_cal = _calendar_feature_matrix(self._history_dates[-self._eff_encoder_len :])
        enc_in = np.concatenate([scaled_hist[:, None], enc_cal], axis=1)[None, :, :]
        dec_in = _calendar_feature_matrix(f_dates)[None, :, :]

        self._net.eval()
        with torch.no_grad():
            preds_scaled, _ = self._net(
                torch.tensor(enc_in, dtype=torch.float32),
                torch.tensor(dec_in, dtype=torch.float32),
            )
        preds = preds_scaled.squeeze(0).cpu().numpy() * self._std + self._mean
        preds = np.maximum(0.0, preds)
        preds_sorted = np.sort(preds, axis=1)
        return QuantileForecast(
            p10=preds_sorted[:, 0].astype(float),
            p50=preds_sorted[:, 1].astype(float),
            p90=preds_sorted[:, 2].astype(float),
        )

    @property
    def is_fallback(self) -> bool:
        """True when the training series was too short for TFT and fell back to Seasonal Naive."""
        return self._fallback is not None

    def feature_importances(self) -> dict[str, float]:
        """Return learned Variable Selection Network importance weights (sum to 1.0)."""
        return dict(self._feature_importances)

    def export_state_bytes(self) -> bytes:
        """Serialize PyTorch model weights and scaler metadata to bytes for MLflow logging."""
        payload = {
            "config": asdict(self.config),
            "mean": self._mean,
            "std": self._std,
            "eff_encoder_len": self._eff_encoder_len,
            "eff_horizon": self._eff_horizon,
            "feature_importances": self._feature_importances,
            "state_dict": self._net.state_dict() if self._net is not None else None,
        }
        buf = io.BytesIO()
        torch.save(payload, buf)
        return buf.getvalue()
