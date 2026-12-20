# Dataset Sources and Shard Format

We evaluate GCD-Mem on two federated ADS-B attack detection benchmarks covering legitimate traffic and five attack classes (`position`, `altitude`, `velocity`, `replay`, and `flooding`):

- **Pirolley**: Derived from the low-altitude ADS-B anomaly benchmark around Toulouse-Blagnac airport reported by Pirolley et al. (*Aerospace Science and Technology*, vol. 168, 2026).
- **ADSBiq**: Multi-region open-network ADS-B tracks across North America and Europe paired with five-class attack injections following standard multiclass ADS-B protocols (Ying et al., *IEEE CNS*, 2019; Çevik and Akleylek, *Internet of Things*, 2025).

## Directory Layout

Place prepared regime shards under `data/<Dataset>/<setting>/` (or `data/<Dataset>/<setting>_m<modes>/` for 3-, 5-, and 10-mode capacity sweeps):

```text
data/<Dataset>/<setting>/
├── edges.json          # {"edges": {"E00": ["S000", ..., "S011"], ..., "E16": [...]}}
├── metadata.json       # Optional metadata ({"num_rounds": 120, "warmup_rounds": 4})
└── shards/
    ├── E00.npz
    ├── ...
    └── E16.npz
```

## Shard Tensor Schema (`E00.npz` .. `E16.npz`)

Each `.npz` archive stores aligned arrays for all 16-frame windows served by regional edge server `E{b}` across 27 standardized kinematic, consistency-residual, and receiver features:

- `X`: `(N_b, 16, 27)` (`float16` or `float32`) — standardized 16-frame ADS-B windows.
- `y`: `(N_b,)` (`uint8` / `int64`) — class label in `{0: normal, 1: position, 2: altitude, 3: velocity, 4: replay, 5: flooding}`.
- `station_idx`: `(N_b,)` (`uint8`) — local station index in `{0, ..., 11}` within edge server `E{b}`.
- `round_id`: `(N_b,)` (`uint8`) — communication round index in `{0, ..., 119}` (`0..3` for Day-1 warm-up and `4..119` for online evaluation).
- `event_id`: `(N_b,)` (`int32`) — operational event identifier grouping consecutive windows from the same flight segment.
- `split`: `(N_b,)` (`uint8`) — trajectory-disjoint local partition (`0`: training set $\mathcal{D}_i^t$, `1`: feedback set $\mathcal{D}_{i,\mathrm{fb}}^t$, `2`: test set).
- `mode_id` *(optional, for Section VI-D capacity evaluation)*: `(N_b,)` (`int16`) — recurring mode index for returning altitude/velocity modes (`-1` for non-recurring classes).
