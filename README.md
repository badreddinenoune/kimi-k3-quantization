# Kimi-K3 FP8 Quantization Toolkit

Offline quantization pipeline for Kimi-K3 MoE models. Dequantizes native MXFP4 checkpoint weights to BF16, then requantizes to FP8 E4M3 with per-block exponent biases.

## Pipeline

```
 HF Checkpoint (MXFP4-packed MoE + BF16 attention)
         │
    ┌────▼────┐
    │ Step 1  │  Dequantize MXFP4 → BF16
    └────┬────┘
         │
    ┌────▼────┐
    │ Step 2  │  Quantize BF16 → FP8 E4M3 (packed)
    └────┬────┘
         │
    ┌────▼────┐
    │ Step 3  │  Quantize BF16 → FP8 E4M3 (stored as BF16)
    └────┬────┘
         │
         ▼
   Quantized Checkpoint
```

## How Dequantization Works

### FP8 E4M3 Format

FP8 E4M3 is an 8-bit floating-point format with 1 sign bit, 4 exponent bits, and 3 mantissa bits. No infinities; the all-ones exponent is used for finite values (max magnitude = 448).

```
 ┌───┬────────┬─────────┐
 │ S │  EEEE  │   MMM   │   8 bits total
 └───┴────────┴─────────┘
   1      4        3

 value = (-1)^S × 2^(E - bias) × (1.MMM)      [normal]
       = (-1)^S × 2^(1 - bias) × (0.MMM)      [denormal, E=0]
```

### Per-Block Quantization with Exponent Bias

Weights are quantized per block (a contiguous slice along one or two dimensions). For each block, the quantizer computes a **shared exponent bias** that aligns the block's dynamic range to the FP8 representable range:

```
bias = max_biased_exponent - floor(log2(max(|block|)))
```

For E4M3 with no infinities, `max_biased_exponent = 15`. The bias shifts the exponent field so that the block's largest value maps to the FP8 max. It is stored as an `int8` scale tensor alongside the quantized weights.

### Quantize (BF16 → FP8)

```python
# 1. Compute per-block max absolute value
max_abs = block.abs().max()

# 2. Derive exponent bias
bias = 15 - floor(log2(max_abs))        # E4M3, no-inf

# 3. Scale input to align with FP8 exponent range
scaled = input * 2^bias

# 4. Truncate mantissa to 3 bits (with RTNE rounding)
quantized = round_to_nearest_even(scaled, mantissa_bits=3)

# 5. Saturate to FP8 max (clamp, don't overflow to inf)
quantized = clamp(quantized, -fp8_max, +fp8_max)

# 6. Pack into 8-bit representation
packed = pack_e4m3(quantized)
```

### Dequantize (FP8 → BF16)

The inverse operation reconstructs the original scale:

```python
# 1. Unpack 8 bits → sign, exponent, mantissa
S, E, M = unpack_e4m3(packed)

# 2. Reconstruct the FP8 value at bias=0
if E > 0:  # normal
    value = (-1)^S * 2^(E - 7) * (1 + M/8)
else:      # denormal
    value = (-1)^S * 2^(-6)   * (M/8)

# 3. Remove the per-block exponent bias to recover original scale
dequantized = value * 2^(-bias)
#           = value * 2^(bias - 127) [internal representation]
```

The key identity: `2^(-bias)` is the **unpack scale**. In code:

```python
unpack_scale = 2.0 ** (127.0 - exponent_bias)   # FloatingPointQuantizer.get_fp_unpack_scale()
dequantized = fp8_value * unpack_scale
```

### Native MXFP4 Dequantization

The source Kimi-K3 checkpoint stores MoE expert weights in MXFP4 format (E2M1, 4 bits per value, two values packed per `uint8` byte). Each group of 32 values shares a BF16 scale factor:

```python
# 1. Split each byte into two 4-bit nibbles
lo = byte & 0x0F          # bits [3:0]
hi = (byte & 0xF0) >> 4   # bits [7:4]

# 2. Unpack each nibble as E2M1 (bias=1):
#    value = (-1)^S * 2^(E-1) * (1.M)   [normal]
#    value = (-1)^S * 2^0    * (0.M)     [denormal]
fp_value = unpack_e2m1(nibble)

# 3. Multiply by per-group BF16 scale
dequantized = fp_value * scale[group_idx]    # group = 32 elements
```

The scale is stored as `int8` and reconstructed to BF16 via bit-shift: `scale_bf16 = (int8_scale << 7).view(bfloat16)`.

## Scripts

| Script | Description |
|--------|-------------|
| `launch_kimi_qnt.sh` | Fans out one Slurm job per checkpoint shard |
| `run_kimi_qnt.sh` | Per-shard worker: dequant MXFP4 → BF16, then quantize to FP8 |
| `process_safetensor_files_fp4_kimi_k3.py` | `FloatingPointQuantizer` class — bit-exact quantize/pack/unpack for configurable FP formats |

## Configuration

FP8 format parameters are specified in `configs/max_align_bias_E4M3.json`:

```json
{
    "mantissa_size": 3,
    "exponent_size": 4,
    "enable_inf": false,
    "is_signed": true,
    "enable_denorm": true,
    "rounding_mode": "RTNE",
    "enable_saturate": true
}
```

- **`enable_inf: false`** — no infinity encoding; max = 448 instead of 240
- **`rounding_mode: RTNE`** — Round to Nearest, Ties to Even (IEEE 754 default)
- **`enable_saturate: true`** — overflow clamps to max instead of producing infinity
- **`enable_denorm: true`** — subnormal values are representable (graceful underflow)

## Dependencies

```
torch
safetensors
```

## Usage

```bash
# Dequant MXFP4 → BF16 + quantize to FP8
bash launch_kimi_qnt.sh
```

All `launch_*.sh` scripts submit jobs via `sngpu` (Slurm wrapper). Adjust paths and job parameters for your cluster.
