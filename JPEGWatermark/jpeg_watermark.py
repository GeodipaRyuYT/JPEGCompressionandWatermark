"""
JPEG Compression from Scratch + Binary Watermarking
=====================================================
Pipeline:
  1. RGB → YCbCr conversion
  2. Chroma subsampling (4:2:0)
  3. 8×8 block splitting
  4. DCT (Discrete Cosine Transform)
  5. Quantization
  6. Zigzag scanning
  7. RLE (Run-Length Encoding)
  8. Huffman encoding
  + Binary watermark embed (LSB on Y channel) & extraction
  + Robustness evaluation across quality factors

Only standard library + numpy + Pillow used.
"""

import numpy as np
from PIL import Image
import os
import io
import struct
import heapq
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

# ══════════════════════════════════════════════════════════════════
# SECTION 1 — STANDARD JPEG QUANTIZATION TABLES
# ══════════════════════════════════════════════════════════════════

# Standard JPEG luminance quantization table (quality=50 baseline)
LUMA_QUANT_BASE = np.array([
    [16, 11, 10, 16, 24,  40,  51,  61],
    [12, 12, 14, 19, 26,  58,  60,  55],
    [14, 13, 16, 24, 40,  57,  69,  56],
    [14, 17, 22, 29, 51,  87,  80,  62],
    [18, 22, 37, 56, 68,  109, 103, 77],
    [24, 35, 55, 64, 81,  104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.float32)

# Standard JPEG chrominance quantization table
CHROMA_QUANT_BASE = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
], dtype=np.float32)

# Zigzag scan order for 8×8 block
ZIGZAG_ORDER = [
     0,  1,  5,  6, 14, 15, 27, 28,
     2,  4,  7, 13, 16, 26, 29, 42,
     3,  8, 12, 17, 25, 30, 41, 43,
     9, 11, 18, 24, 31, 40, 44, 53,
    10, 19, 23, 32, 39, 45, 52, 54,
    20, 22, 33, 38, 46, 51, 55, 60,
    21, 34, 37, 47, 50, 56, 59, 61,
    35, 36, 48, 49, 57, 58, 62, 63,
]

def build_zigzag_indices():
    """Build (row, col) index pairs in zigzag order for an 8×8 block."""
    indices = []
    for flat in ZIGZAG_ORDER:
        r, c = divmod(flat, 8)
        indices.append((r, c))
    return indices

ZIGZAG_IDX = build_zigzag_indices()


# ══════════════════════════════════════════════════════════════════
# SECTION 2 — COLOR SPACE CONVERSION
# ══════════════════════════════════════════════════════════════════

def rgb_to_ycbcr(img: np.ndarray) -> np.ndarray:
    """
    Convert RGB image (H×W×3, uint8) to YCbCr (H×W×3, float32).
    Uses the standard JPEG/ITU-R BT.601 formula.
    Y  ∈ [0, 255]
    Cb ∈ [0, 255]  (128 = neutral)
    Cr ∈ [0, 255]  (128 = neutral)
    """
    img = img.astype(np.float32)
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    Y  =  0.299    * R + 0.587    * G + 0.114    * B
    Cb = -0.168736 * R - 0.331264 * G + 0.500    * B + 128.0
    Cr =  0.500    * R - 0.418688 * G - 0.081312 * B + 128.0
    return np.stack([Y, Cb, Cr], axis=-1)


def ycbcr_to_rgb(img: np.ndarray) -> np.ndarray:
    """
    Convert YCbCr (H×W×3, float32) back to RGB (H×W×3, uint8).
    """
    Y  = img[..., 0]
    Cb = img[..., 1] - 128.0
    Cr = img[..., 2] - 128.0
    R = Y + 1.402    * Cr
    G = Y - 0.344136 * Cb - 0.714136 * Cr
    B = Y + 1.772    * Cb
    rgb = np.stack([R, G, B], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════
# SECTION 3 — CHROMA SUBSAMPLING (4:2:0)
# ══════════════════════════════════════════════════════════════════

def chroma_subsample(ycbcr: np.ndarray) -> tuple:
    """
    4:2:0 subsampling: Cb and Cr are downsampled 2× in both H and W.
    Returns (Y, Cb_sub, Cr_sub).
    """
    Y  = ycbcr[..., 0]
    Cb = ycbcr[..., 1]
    Cr = ycbcr[..., 2]
    # Downsample by averaging 2×2 blocks
    Cb_sub = (Cb[0::2, 0::2] + Cb[0::2, 1::2] +
              Cb[1::2, 0::2] + Cb[1::2, 1::2]) / 4.0
    Cr_sub = (Cr[0::2, 0::2] + Cr[0::2, 1::2] +
              Cr[1::2, 0::2] + Cr[1::2, 1::2]) / 4.0
    return Y, Cb_sub, Cr_sub


def chroma_upsample(Y: np.ndarray, Cb_sub: np.ndarray,
                    Cr_sub: np.ndarray) -> np.ndarray:
    """Upsample Cb/Cr back to full resolution via nearest-neighbor."""
    h, w = Y.shape
    Cb = np.repeat(np.repeat(Cb_sub, 2, axis=0), 2, axis=1)[:h, :w]
    Cr = np.repeat(np.repeat(Cr_sub, 2, axis=0), 2, axis=1)[:h, :w]
    return np.stack([Y, Cb, Cr], axis=-1)


# ══════════════════════════════════════════════════════════════════
# SECTION 4 — 8×8 BLOCK OPERATIONS
# ══════════════════════════════════════════════════════════════════

def pad_to_multiple(channel: np.ndarray, multiple: int = 8) -> np.ndarray:
    """Pad a 2D channel so H and W are multiples of `multiple`."""
    h, w = channel.shape
    ph = (multiple - h % multiple) % multiple
    pw = (multiple - w % multiple) % multiple
    return np.pad(channel, ((0, ph), (0, pw)), mode='edge')


def split_into_blocks(channel: np.ndarray) -> np.ndarray:
    """
    Split a 2D channel (H×W) into non-overlapping 8×8 blocks.
    H and W must be multiples of 8.
    Returns array of shape (nH, nW, 8, 8).
    """
    h, w = channel.shape
    assert h % 8 == 0 and w % 8 == 0, "Dimensions must be multiples of 8"
    return channel.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)


def merge_blocks(blocks: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """
    Merge (nH, nW, 8, 8) blocks back into a 2D channel and crop to original size.
    """
    nH, nW, _, _ = blocks.shape
    channel = blocks.transpose(0, 2, 1, 3).reshape(nH * 8, nW * 8)
    return channel[:orig_h, :orig_w]


# ══════════════════════════════════════════════════════════════════
# SECTION 5 — DCT  (2D, 8×8)
# ══════════════════════════════════════════════════════════════════

def dct_1d_basis() -> np.ndarray:
    """
    Precompute the 8×8 DCT-II basis matrix D such that
    DCT(x) = D @ x   and   IDCT(X) = D.T @ X
    """
    N = 8
    D = np.zeros((N, N), dtype=np.float64)
    for k in range(N):
        for n in range(N):
            D[k, n] = np.cos(np.pi * k * (2 * n + 1) / (2 * N))
    # Orthonormal scaling
    D[0, :] *= 1.0 / np.sqrt(N)
    D[1:, :] *= np.sqrt(2.0 / N)
    return D

DCT_MATRIX = dct_1d_basis()
DCT_MATRIX_T = DCT_MATRIX.T


def dct2(block: np.ndarray) -> np.ndarray:
    """2D DCT-II of an 8×8 block: D @ block @ D.T"""
    return DCT_MATRIX @ block.astype(np.float64) @ DCT_MATRIX_T


def idct2(block: np.ndarray) -> np.ndarray:
    """2D inverse DCT (DCT-III) of an 8×8 block: D.T @ block @ D"""
    return DCT_MATRIX_T @ block.astype(np.float64) @ DCT_MATRIX


def apply_dct_to_blocks(blocks: np.ndarray) -> np.ndarray:
    """Apply 2D DCT to every 8×8 block. Input: (nH, nW, 8, 8)."""
    nH, nW = blocks.shape[:2]
    out = np.zeros_like(blocks, dtype=np.float64)
    for i in range(nH):
        for j in range(nW):
            out[i, j] = dct2(blocks[i, j])
    return out


def apply_idct_to_blocks(blocks: np.ndarray) -> np.ndarray:
    """Apply 2D IDCT to every 8×8 block. Input: (nH, nW, 8, 8)."""
    nH, nW = blocks.shape[:2]
    out = np.zeros_like(blocks, dtype=np.float64)
    for i in range(nH):
        for j in range(nW):
            out[i, j] = idct2(blocks[i, j])
    return out


# ══════════════════════════════════════════════════════════════════
# SECTION 6 — QUANTIZATION
# ══════════════════════════════════════════════════════════════════

def scale_quant_table(base_table: np.ndarray, quality: int) -> np.ndarray:
    """
    Scale a quantization table for a given JPEG quality factor (1–95).
    Standard JPEG formula:
      quality < 50 → scale = 5000 / quality
      quality ≥ 50 → scale = 200 - 2*quality
    """
    quality = max(1, min(95, quality))
    if quality < 50:
        scale = 5000.0 / quality
    else:
        scale = 200.0 - 2.0 * quality
    table = np.floor((base_table * scale + 50) / 100).astype(np.float32)
    return np.clip(table, 1, 255)


def quantize_blocks(dct_blocks: np.ndarray, quant_table: np.ndarray) -> np.ndarray:
    """Divide each DCT block by the quant table and round to nearest int."""
    return np.round(dct_blocks / quant_table).astype(np.int32)


def dequantize_blocks(quant_blocks: np.ndarray, quant_table: np.ndarray) -> np.ndarray:
    """Multiply quantized blocks by the quant table to recover DCT coefficients."""
    return (quant_blocks * quant_table).astype(np.float64)


# ══════════════════════════════════════════════════════════════════
# SECTION 7 — ZIGZAG SCANNING
# ══════════════════════════════════════════════════════════════════

def zigzag_scan(block: np.ndarray) -> np.ndarray:
    """Flatten an 8×8 block into a 64-element array in zigzag order."""
    return np.array([block[r, c] for r, c in ZIGZAG_IDX], dtype=np.int32)


def inverse_zigzag(flat: np.ndarray) -> np.ndarray:
    """Reconstruct an 8×8 block from a 64-element zigzag-ordered array."""
    block = np.zeros((8, 8), dtype=np.int32)
    for idx, (r, c) in enumerate(ZIGZAG_IDX):
        block[r, c] = flat[idx]
    return block


def zigzag_all_blocks(quant_blocks: np.ndarray) -> list:
    """
    Apply zigzag scan to every block.
    Returns list of 1D int32 arrays, length = nH*nW.
    """
    nH, nW = quant_blocks.shape[:2]
    result = []
    for i in range(nH):
        for j in range(nW):
            result.append(zigzag_scan(quant_blocks[i, j]))
    return result


# ══════════════════════════════════════════════════════════════════
# SECTION 8 — RUN-LENGTH ENCODING (RLE)
# ══════════════════════════════════════════════════════════════════

def rle_encode(zigzag_flat: np.ndarray) -> list:
    """
    JPEG-style RLE on AC coefficients (index 1–63).
    DC coefficient (index 0) is handled separately (returned as-is).

    Returns:
      [(dc_value, [(run_length, ac_value), ..., 'EOB']), ...]
    """
    dc = int(zigzag_flat[0])
    ac = zigzag_flat[1:]

    rle = []
    zero_run = 0
    for val in ac:
        if val == 0:
            zero_run += 1
        else:
            # JPEG limits run to 15; emit ZRL (15,0) if needed
            while zero_run > 15:
                rle.append((15, 0))   # ZRL symbol
                zero_run -= 16
            rle.append((zero_run, int(val)))
            zero_run = 0
    rle.append('EOB')  # End of Block
    return dc, rle


def rle_decode(dc: int, rle: list) -> np.ndarray:
    """
    Decode RLE back to a 64-element zigzag array.
    """
    flat = [dc]
    for sym in rle:
        if sym == 'EOB':
            # Fill remaining with zeros
            flat.extend([0] * (64 - len(flat)))
            break
        run, val = sym
        flat.extend([0] * run)
        flat.append(val)
    return np.array(flat[:64], dtype=np.int32)


# ══════════════════════════════════════════════════════════════════
# SECTION 9 — HUFFMAN CODING
# ══════════════════════════════════════════════════════════════════

@dataclass(order=True)
class HuffNode:
    freq: int
    symbol: Any = field(default=None, compare=False)
    left: Any  = field(default=None, compare=False)
    right: Any = field(default=None, compare=False)


def build_huffman_tree(symbols: list) -> HuffNode:
    """Build a Huffman tree from a flat list of symbols."""
    freq = Counter(symbols)
    heap = [HuffNode(f, s) for s, f in freq.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        heapq.heappush(heap, HuffNode(a.freq + b.freq, left=a, right=b))
    return heap[0]


def build_codebook(node: HuffNode, prefix: str = '',
                   codebook: dict = None) -> dict:
    """Recursively build symbol → bitstring mapping from Huffman tree."""
    if codebook is None:
        codebook = {}
    if node.symbol is not None:
        codebook[node.symbol] = prefix or '0'
    else:
        build_codebook(node.left,  prefix + '0', codebook)
        build_codebook(node.right, prefix + '1', codebook)
    return codebook


def huffman_encode(symbols: list, codebook: dict) -> str:
    """Encode a list of symbols into a bitstring."""
    return ''.join(codebook[s] for s in symbols)


def huffman_decode(bitstring: str, tree: HuffNode) -> list:
    """Decode a bitstring back to symbols using the Huffman tree."""
    result = []
    node = tree
    for bit in bitstring:
        node = node.left if bit == '0' else node.right
        if node.symbol is not None:
            result.append(node.symbol)
            node = tree
    return result


def symbols_from_rle(dc: int, rle: list) -> list:
    """
    Flatten (dc, rle_list) into a flat symbol list for Huffman coding.
    Format: ['DC', dc_val, 'AC', run, val, ..., 'EOB', ...]
    """
    syms = ['DC', dc]
    for sym in rle:
        if sym == 'EOB':
            syms.append('EOB')
        else:
            run, val = sym
            syms += ['AC', run, val]
    return syms


def symbols_to_rle(syms: list, pos: int) -> tuple:
    """
    Parse a flat symbol list back to (dc, rle) starting at position pos.
    Returns (dc, rle, new_pos).
    """
    assert syms[pos] == 'DC'
    dc = syms[pos + 1]
    pos += 2
    rle = []
    while pos < len(syms):
        s = syms[pos]
        if s == 'EOB':
            rle.append('EOB')
            pos += 1
            break
        elif s == 'AC':
            run = syms[pos + 1]
            val = syms[pos + 2]
            rle.append((run, val))
            pos += 3
        else:
            break
    return dc, rle, pos


# ══════════════════════════════════════════════════════════════════
# SECTION 10 — BINARY WATERMARK (LSB on Y channel)
# ══════════════════════════════════════════════════════════════════

def generate_binary_watermark(shape: tuple, seed: int = 42) -> np.ndarray:
    """
    Generate a pseudo-random binary watermark (0/1 values).
    shape: (H, W) matching the Y channel.
    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=shape, dtype=np.uint8)


def embed_watermark_lsb(y_channel: np.ndarray,
                         watermark: np.ndarray) -> np.ndarray:
    """
    Embed binary watermark into the LSB of the Y (luminance) channel.
    y_channel: float32 [0, 255]
    watermark:  uint8  {0, 1}
    Returns modified y_channel as float32.
    """
    y_int = np.clip(np.round(y_channel), 0, 255).astype(np.uint8)
    y_wm  = (y_int & 0xFE) | watermark.astype(np.uint8)  # clear LSB, set wm bit
    return y_wm.astype(np.float32)


def extract_watermark_lsb(y_channel: np.ndarray) -> np.ndarray:
    """
    Extract the LSB watermark from the Y channel.
    Returns binary array {0, 1}.
    """
    y_int = np.clip(np.round(y_channel), 0, 255).astype(np.uint8)
    return (y_int & 0x01).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════
# SECTION 11 — FULL JPEG-LIKE ENCODE / DECODE PIPELINE
# ══════════════════════════════════════════════════════════════════

def encode(rgb: np.ndarray, quality: int) -> dict:
    """
    Encode an RGB image through the full JPEG-like pipeline.

    Returns a dict (the 'bitstream') containing everything needed to decode:
      - huffman bitstrings + trees for Y, Cb, Cr
      - quantization tables
      - original dimensions
      - padded dimensions
    """
    orig_h, orig_w = rgb.shape[:2]

    # Step 1: RGB → YCbCr
    ycbcr = rgb_to_ycbcr(rgb)

    # Step 2: Chroma subsampling 4:2:0
    Y, Cb_sub, Cr_sub = chroma_subsample(ycbcr)

    # Step 3: Pad to multiple of 8
    Y_pad   = pad_to_multiple(Y)
    Cb_pad  = pad_to_multiple(Cb_sub)
    Cr_pad  = pad_to_multiple(Cr_sub)

    pad_h, pad_w    = Y_pad.shape
    pad_h_c, pad_w_c = Cb_pad.shape

    # Shift to [-128, 127] for DCT
    Y_shift  = Y_pad  - 128.0
    Cb_shift = Cb_pad - 128.0
    Cr_shift = Cr_pad - 128.0

    # Step 4: Quantization tables scaled by quality
    q_luma   = scale_quant_table(LUMA_QUANT_BASE,   quality)
    q_chroma = scale_quant_table(CHROMA_QUANT_BASE, quality)

    channel_data = {}
    for name, channel, qtable in [('Y',  Y_shift,  q_luma),
                                   ('Cb', Cb_shift, q_chroma),
                                   ('Cr', Cr_shift, q_chroma)]:
        # Step 4: Split into 8×8 blocks
        blocks = split_into_blocks(channel)

        # Step 5: DCT
        dct_blocks = apply_dct_to_blocks(blocks)

        # Step 6: Quantize
        quant_blocks = quantize_blocks(dct_blocks, qtable)

        # Step 7: Zigzag scan
        zz_list = zigzag_all_blocks(quant_blocks)

        # Step 8: RLE
        rle_list = [rle_encode(zz) for zz in zz_list]

        # Step 9: Huffman
        all_syms = []
        for dc, rle in rle_list:
            all_syms.extend(symbols_from_rle(dc, rle))

        tree     = build_huffman_tree(all_syms)
        codebook = build_codebook(tree)
        bitstring = huffman_encode(all_syms, codebook)

        nH, nW = blocks.shape[:2]
        channel_data[name] = {
            'bitstring': bitstring,
            'tree': tree,
            'n_blocks': (nH, nW),
        }

    return {
        'channel_data': channel_data,
        'q_luma':   q_luma,
        'q_chroma': q_chroma,
        'orig_h':   orig_h,
        'orig_w':   orig_w,
        'pad_h':    pad_h,
        'pad_w':    pad_w,
        'pad_h_c':  pad_h_c,
        'pad_w_c':  pad_w_c,
        'quality':  quality,
    }


def decode(bitstream: dict) -> np.ndarray:
    """
    Decode a bitstream dict back to an RGB uint8 image.
    """
    channel_data = bitstream['channel_data']
    q_luma   = bitstream['q_luma']
    q_chroma = bitstream['q_chroma']
    orig_h   = bitstream['orig_h']
    orig_w   = bitstream['orig_w']
    pad_h    = bitstream['pad_h']
    pad_w    = bitstream['pad_w']
    pad_h_c  = bitstream['pad_h_c']
    pad_w_c  = bitstream['pad_w_c']

    decoded_channels = {}
    for name, qtable, ph, pw in [
            ('Y',  q_luma,   pad_h,   pad_w),
            ('Cb', q_chroma, pad_h_c, pad_w_c),
            ('Cr', q_chroma, pad_h_c, pad_w_c)]:
        cd = channel_data[name]
        nH, nW = cd['n_blocks']

        # Huffman decode
        syms = huffman_decode(cd['bitstring'], cd['tree'])

        # Parse RLE from symbols
        rle_list = []
        pos = 0
        while pos < len(syms):
            dc, rle, pos = symbols_to_rle(syms, pos)
            rle_list.append((dc, rle))

        # Inverse RLE → zigzag arrays → 8×8 blocks
        quant_blocks = np.zeros((nH, nW, 8, 8), dtype=np.int32)
        idx = 0
        for i in range(nH):
            for j in range(nW):
                dc, rle = rle_list[idx]
                flat = rle_decode(dc, rle)
                quant_blocks[i, j] = inverse_zigzag(flat)
                idx += 1

        # Dequantize
        dct_blocks = dequantize_blocks(quant_blocks, qtable)

        # IDCT
        spatial = apply_idct_to_blocks(dct_blocks)

        # Merge blocks, crop, un-shift
        channel = merge_blocks(spatial, ph, pw) + 128.0
        decoded_channels[name] = channel

    Y    = decoded_channels['Y'][:orig_h, :orig_w]
    Cb_s = decoded_channels['Cb']
    Cr_s = decoded_channels['Cr']

    # Upsample chroma
    ycbcr_full = chroma_upsample(Y, Cb_s, Cr_s)
    ycbcr_crop = ycbcr_full[:orig_h, :orig_w]

    # YCbCr → RGB
    return ycbcr_to_rgb(ycbcr_crop)


# ══════════════════════════════════════════════════════════════════
# SECTION 12 — QUALITY METRICS
# ══════════════════════════════════════════════════════════════════

def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))

def psnr(a: np.ndarray, b: np.ndarray, maxval: float = 255.0) -> float:
    m = mse(a, b)
    return float('inf') if m == 0 else 10 * np.log10(maxval ** 2 / m)

def bit_error_rate(wm_orig: np.ndarray, wm_ext: np.ndarray) -> float:
    return float(np.mean(wm_orig.astype(np.uint8) != wm_ext.astype(np.uint8)))

def normalized_correlation(wm_orig: np.ndarray, wm_ext: np.ndarray) -> float:
    o = wm_orig.astype(np.float64)
    e = wm_ext.astype(np.float64)
    denom = np.sqrt(np.sum(o**2) * np.sum(e**2))
    return float(np.sum(o * e) / denom) if denom > 0 else 0.0


# ══════════════════════════════════════════════════════════════════
# SECTION 13 — MAIN EVALUATION PIPELINE
# ══════════════════════════════════════════════════════════════════

def run(image_path: str,
        output_dir: str = "jpeg_wm_output",
        quality_factors: list = None,
        ber_threshold: float = 0.45,
        seed: int = 42):
    """
    Full pipeline:
      - Load image
      - Embed binary watermark (LSB on Y channel)
      - For each QF: encode → decode → extract watermark → metrics
      - Report minimum QF that still preserves watermark
    """
    if quality_factors is None:
        quality_factors = list(range(5, 100, 5))

    os.makedirs(output_dir, exist_ok=True)

    # ── Load ──
    pil_img = Image.open(image_path).convert('RGB')
    rgb = np.array(pil_img)
    h, w = rgb.shape[:2]
    print(f"Loaded: {image_path}  |  {w}×{h} px")

    # ── Generate & embed binary watermark on Y channel ──
    ycbcr    = rgb_to_ycbcr(rgb)
    Y_orig   = ycbcr[..., 0].copy()
    watermark = generate_binary_watermark((h, w), seed=seed)
    Y_wm     = embed_watermark_lsb(Y_orig, watermark)

    # Rebuild RGB with watermarked Y
    ycbcr_wm = ycbcr.copy()
    ycbcr_wm[..., 0] = Y_wm
    rgb_wm = ycbcr_to_rgb(ycbcr_wm)

    # Save originals
    Image.fromarray(rgb).save(os.path.join(output_dir, "00_original.png"))
    Image.fromarray(rgb_wm).save(os.path.join(output_dir, "01_watermarked.png"))
    Image.fromarray(watermark * 255).save(
        os.path.join(output_dir, "02_watermark_binary.png"))

    print(f"Watermark embedded (binary LSB, {watermark.sum()} set bits / {h*w} total)\n")

    sep = "─" * 72
    header = f"{'QF':>4} │ {'PSNR(dB)':>9} │ {'MSE':>8} │ {'NC':>6} │ {'BER':>6} │ Status"
    print(header)
    print(sep)

    results = []
    destroyed_qf = None

    for qf in quality_factors:
        # Full JPEG-like encode → decode
        bitstream  = encode(rgb_wm, quality=qf)
        rgb_dec    = decode(bitstream)

        # Extract watermark from decoded image
        ycbcr_dec  = rgb_to_ycbcr(rgb_dec)
        Y_dec      = ycbcr_dec[..., 0]
        wm_ext     = extract_watermark_lsb(Y_dec)

        # Metrics
        img_psnr  = psnr(rgb, rgb_dec)
        img_mse   = mse(rgb, rgb_dec)
        ber       = bit_error_rate(watermark, wm_ext)
        nc        = normalized_correlation(watermark.astype(np.float64),
                                           wm_ext.astype(np.float64))

        alive  = ber < ber_threshold
        status = "✓ Intact   " if alive else "✗ Destroyed"
        if not alive and destroyed_qf is None:
            destroyed_qf = qf

        print(f"{qf:>4} │ {img_psnr:>9.2f} │ {img_mse:>8.2f} │ {nc:>6.3f} │ {ber:>6.3f} │ {status}")

        # Save decoded image & extracted watermark at selected QFs
        if qf in {5, 10, 20, 30, 50, 75, 95}:
            Image.fromarray(rgb_dec).save(
                os.path.join(output_dir, f"decoded_qf{qf:02d}.png"))
            Image.fromarray(wm_ext * 255).save(
                os.path.join(output_dir, f"extracted_wm_qf{qf:02d}.png"))

        results.append(dict(qf=qf, psnr=img_psnr, mse=img_mse, nc=nc, ber=ber))

    print(sep)

    if destroyed_qf is not None:
        safe_qf = destroyed_qf + 5
        print(f"\n⚠  Watermark DESTROYED at QF ≤ {destroyed_qf}  (BER ≥ {ber_threshold})")
        print(f"   Minimum QF to preserve watermark: {safe_qf}")
    else:
        print(f"\n✓  Watermark survived ALL quality factors tested.")

    # Save CSV
    csv_path = os.path.join(output_dir, "results.csv")
    with open(csv_path, 'w') as f:
        f.write("QF,PSNR,MSE,NC,BER\n")
        for r in results:
            f.write(f"{r['qf']},{r['psnr']:.4f},{r['mse']:.4f},"
                    f"{r['nc']:.4f},{r['ber']:.4f}\n")

    print(f"\nResults → {csv_path}")
    print(f"Images  → {output_dir}/")
    return results


# ══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import sys

    # Usage:
    #   python jpeg_watermark.py <image.jpg> [output_dir]
    #
    # No image → generates a synthetic 128×128 gradient test image.

    if len(sys.argv) < 2:
        print("No image path given — generating synthetic 128×128 test image...")
        rng = np.random.default_rng(0)
        h, w = 128, 128
        x = np.linspace(0, 2 * np.pi, w)
        y = np.linspace(0, 2 * np.pi, h)
        xx, yy = np.meshgrid(x, y)
        R = np.clip((np.sin(xx) * 127 + 128), 0, 255).astype(np.uint8)
        G = np.clip((np.cos(yy) * 127 + 128), 0, 255).astype(np.uint8)
        B = np.clip((np.sin(xx + yy) * 127 + 128), 0, 255).astype(np.uint8)
        synthetic = np.stack([R, G, B], axis=-1)
        Image.fromarray(synthetic).save("synthetic_face.png")
        image_path = "synthetic_face.png"
    else:
        image_path = sys.argv[1]

    out_dir = sys.argv[2] if len(sys.argv) > 2 else "jpeg_wm_output"

    run(
        image_path=image_path,
        output_dir=out_dir,
        quality_factors=list(range(5, 100, 5)),
        ber_threshold=0.45,
        seed=42,
    )
