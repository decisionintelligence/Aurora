import numpy as np
import torch
import torch.nn as nn

from .configuration_aurora import AuroraConfig
from .util_functions import sinusoidal_position_embedding, causal_attention_mask


class PrototypeRetriever(nn.Module):
    def __init__(self, config: AuroraConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.num_prototypes = config.num_prototypes
        self.token_len = config.token_len

        self.prototypes = nn.Parameter(torch.empty(self.num_prototypes, self.token_len))
        self._initialize_prototypes()
        self.retriever = Retriever(config)

    @torch.no_grad()
    def _initialize_prototypes(self, random_seed=2021):
        """Balance the bank across shape families, then blend a subset of the rows."""
        rng = np.random.default_rng(random_seed)
        t = np.linspace(0.0, 1.0, self.token_len)

        def uniform(n, low=0.0, high=1.0):
            return rng.uniform(low, high, (n, 1))

        def cycles(n):
            # Sample periods on a log scale, with at least four samples per cycle.
            return np.exp(uniform(n, 0, np.log(max(1, (self.token_len - 1) / 4))))

        def phase(n):
            return cycles(n) * t + uniform(n)

        def trend(n):
            return t ** np.exp(uniform(n, -1.5, 1.5))

        def turning_point(n):
            offset = t - uniform(n, 0.1, 0.9)
            return np.maximum(-offset, offset * uniform(n, 0.25, 4))

        def level_shifts(n):
            levels = (t >= uniform(n, 0.05, 0.95)).astype(float)
            for _ in range(3):
                jump = uniform(n, -1, 1) * (uniform(n) < 0.5)
                levels += jump * (t >= uniform(n, 0.05, 0.95))
            return levels

        def pulse(n):
            # Stratify peak locations so even narrow events span the whole window.
            center = (rng.permutation(n)[:, None] + uniform(n)) / n
            min_width = 0.5 / max(2, self.token_len - 1)
            width = np.exp(uniform(n, np.log(min_width), np.log(0.25)))
            return np.exp(-0.5 * ((t - center) / width) ** 2)

        def plateau(n):
            return np.abs(t - uniform(n, 0.1, 0.9)) < uniform(n, 0.04, 0.3)

        def seasonal(n):
            return np.sin(2 * np.pi * phase(n))

        def multi_seasonal(n):
            return seasonal(n) + uniform(n, 0.3, 1.0) * seasonal(n)

        def chirp(n):
            start, end = cycles(n), cycles(n)
            return np.sin(2 * np.pi * (uniform(n) + start * t + 0.5 * (end - start) * t**2))

        def damped(n):
            return seasonal(n) * np.exp(-uniform(n, 1, 6) * t)

        def asymmetric_wave(n):
            position = phase(n) % 1
            peak = uniform(n, 0.01, 0.99)
            return np.minimum(position / peak, (1 - position) / (1 - peak))

        def square_wave(n):
            return phase(n) % 1 < uniform(n, 0.2, 0.8)

        def regime_switch(n):
            after = seasonal(n) * uniform(n, 0.25, 2) + uniform(n, -2, 2)
            return np.where(t < uniform(n, 0.15, 0.85), seasonal(n), after)

        def intermittent(n):
            events = rng.random((n, self.token_len)) < uniform(n, 0.02, 0.2)
            events[np.arange(n), rng.integers(self.token_len, size=n)] = True
            return events * rng.lognormal(size=events.shape)

        def band_limited_noise(n):
            # Vary both the dominant frequency and the bandwidth of the texture.
            freq = np.fft.rfftfreq(self.token_len)
            distance = (freq - uniform(n, 0, 0.5)) / uniform(n, 0.02, 0.15)
            spectrum = np.fft.rfft(rng.standard_normal((n, self.token_len)))
            return np.fft.irfft(spectrum * np.exp(-0.5 * distance**2), n=self.token_len)

        def random_walk(n):
            return rng.standard_normal((n, self.token_len)).cumsum(axis=1)

        def volatility_shift(n):
            scale = np.where(t < uniform(n, 0.2, 0.8), uniform(n, 0.05, 0.4), 1.0)
            return scale * rng.standard_normal((n, self.token_len))

        families = (
            trend, seasonal, level_shifts, pulse, random_walk, chirp, intermittent,
            turning_point, band_limited_noise, plateau, multi_seasonal, regime_switch,
            damped, asymmetric_wave, square_wave, volatility_shift,
        )
        bank = np.empty((self.num_prototypes, self.token_len), dtype=np.float32)
        for i, generate in enumerate(families[:self.num_prototypes]):
            rows = bank[i::len(families)]
            rows[:] = generate(len(rows))

        # Equalize scales before mixing so high-amplitude families cannot dominate.
        bank -= bank.mean(axis=1, keepdims=True)
        bank /= np.maximum(bank.std(axis=1, keepdims=True), 1e-6)
        bank *= rng.choice([-1, 1], size=(self.num_prototypes, 1))
        reverse = rng.random(self.num_prototypes) < 0.5
        bank[reverse] = bank[reverse, ::-1]

        # Keep most shapes clean; combine the rest with another pattern and noise.
        n = self.num_prototypes // 3
        mixed, other = rng.choice(self.num_prototypes, size=(2, n), replace=False)
        bank[mixed] += uniform(n, 0.25, 0.85) * bank[other]
        bank[mixed] += uniform(n, 0, 0.15) * rng.standard_normal((n, self.token_len))
        self.prototypes.copy_(torch.from_numpy(bank))

    def forward(self, x, output_token_len):
        """
        Args:
            x: Input representation with shape [B, k, d]
        Returns:
            synthetic_protos: [B, F, p] (Normalized)
        """
        # Calculate distribution [B, F, M]
        dist = self.retriever(x, output_token_len)

        # Weighted combination of prototypes [B, F, p]
        synthetic_protos = torch.matmul(dist, self.prototypes)

        # Normalize the retrieved mixture independently for each output token.
        mean = synthetic_protos.mean(dim=-1, keepdim=True).detach()
        std = synthetic_protos.std(dim=-1, keepdim=True).detach() + 1e-5
        synthetic_protos = (synthetic_protos - mean) / std

        return synthetic_protos


class Retriever(nn.Module):
    def __init__(self, config: AuroraConfig):
        super().__init__()
        self.input_emb = nn.Sequential(nn.LayerNorm(config.hidden_size),
                                       nn.Linear(config.hidden_size, config.hidden_size))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=config.hidden_size,
                nhead=config.num_attention_heads,
                dim_feedforward=config.intermediate_size,
                dropout=config.dropout_rate,
                batch_first=True,
            ),
            norm=nn.LayerNorm(config.hidden_size),
            num_layers=config.num_retriever_enc_layers,
        )
        self.decoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=config.hidden_size,
                nhead=config.num_attention_heads,
                dim_feedforward=config.intermediate_size,
                dropout=config.dropout_rate,
                batch_first=True,
            ),
            norm=nn.LayerNorm(config.hidden_size),
            num_layers=config.num_retriever_dec_layers,
        )

        self.head = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size),  # Combine context and position information
            nn.LayerNorm(config.intermediate_size),
            nn.SiLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.intermediate_size, config.num_prototypes),  # Predict prototype distribution
            nn.Softmax(dim=-1)
        )

        self.hidden_size = config.hidden_size

    def forward(self, x, output_token_len):
        x_encoded = self.input_emb(x)
        enc_attn_mask = causal_attention_mask(x.shape[1]).to(x.device)
        enc_output = self.encoder(x_encoded, mask=enc_attn_mask.squeeze(0).squeeze(0))  # Shape: [B, k, d]

        enc_output = enc_output[:, -1:, :]

        dec = enc_output.repeat(1, output_token_len, 1)

        pos_embeds = sinusoidal_position_embedding(
            batch_size=dec.shape[0], num_heads=1,
            max_len=output_token_len, output_dim=self.hidden_size,
            device=dec.device).squeeze(1)

        embeds = dec + pos_embeds

        dec_attn_mask = causal_attention_mask(output_token_len).to(x.device)
        dec_output = self.decoder(embeds, mask=dec_attn_mask.squeeze(0).squeeze(0))

        dist = self.head(dec_output)  # Shape: [B, F, M]

        return dist
