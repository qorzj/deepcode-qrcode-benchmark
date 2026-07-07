"""
Pure Python QR Code decoder.
Dependencies: PIL (Pillow), numpy, and Python standard library.
Supports QR code versions 1-6, ECL L/M/Q/H, Byte/Numeric/Alphanumeric modes.
"""

from PIL import Image
import numpy as np
from collections import namedtuple

# ============================================================================
# GF(256) arithmetic tables
# ============================================================================

# Primitive polynomial: x^8 + x^4 + x^3 + x^2 + 1 = 0x11D
EXP_TABLE = [0] * 512
LOG_TABLE = [0] * 256

def _init_gf256():
    x = 1
    for i in range(255):
        EXP_TABLE[i] = x
        EXP_TABLE[i + 255] = x   # double-size for easy multiply
        LOG_TABLE[x] = i
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
_init_gf256()

def gf_mul(a, b):
    """Multiply two GF(256) elements."""
    if a == 0 or b == 0:
        return 0
    return EXP_TABLE[LOG_TABLE[a] + LOG_TABLE[b]]

def gf_inv(a):
    """Inverse in GF(256)."""
    if a == 0:
        raise ZeroDivisionError("gf_inv(0)")
    return EXP_TABLE[255 - LOG_TABLE[a]]

def gf_poly_scale(p, x):
    return [gf_mul(c, x) for c in p]

def gf_poly_add(p, q):
    """Add two GF(256) polynomials (same as XOR for GF(2^n))."""
    if len(p) < len(q):
        p, q = q, p
    result = p[:]
    offset = len(p) - len(q)
    for i, c in enumerate(q):
        result[i + offset] ^= c
    # Strip leading zeros
    while result and result[0] == 0:
        result.pop(0)
    return result or [0]

def gf_poly_mul(p, q):
    """Multiply two GF(256) polynomials."""
    result = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            result[i + j] ^= gf_mul(a, b)
    return result

def gf_poly_eval(poly, x):
    """Evaluate a GF(256) polynomial at x."""
    y = poly[0]
    for c in poly[1:]:
        y = gf_mul(y, x) ^ c
    return y

# RS generator polynomials for each EC count
RS_GEN_POLY = {
    7:  [1, 127, 122, 154, 164, 11, 68, 117],
    10: [1, 216, 194, 159, 111, 199, 94, 95, 113, 157, 193],
    13: [1, 137, 73, 227, 17, 177, 17, 52, 13, 46, 43, 83, 132, 120],
    15: [1, 29, 196, 111, 163, 112, 74, 10, 105, 105, 139, 132, 151, 32, 134, 26],
    16: [1, 59, 13, 104, 189, 68, 209, 30, 8, 163, 65, 41, 229, 98, 50, 36, 59],
    17: [1, 119, 66, 83, 120, 119, 22, 197, 83, 249, 41, 143, 134, 85, 53, 125, 99, 79],
    18: [1, 239, 251, 183, 113, 149, 175, 199, 215, 240, 220, 73, 82, 173, 75, 32, 67, 217, 146],
    20: [1, 152, 185, 240, 5, 111, 99, 6, 220, 112, 150, 69, 36, 187, 22, 228, 198, 121, 121, 165, 174],
    22: [1, 89, 179, 131, 176, 182, 244, 19, 189, 69, 40, 28, 137, 29, 123, 67, 253, 86, 218, 230, 26, 145, 245],
    24: [1, 122, 118, 169, 70, 178, 237, 216, 102, 115, 150, 229, 73, 130, 72, 61, 43, 206, 1, 237, 247, 127, 217, 144, 117],
    26: [1, 246, 51, 183, 4, 136, 98, 199, 152, 77, 56, 206, 24, 145, 40, 209, 117, 233, 42, 135, 68, 70, 144, 146, 77, 43, 94],
    28: [1, 252, 9, 28, 13, 18, 251, 208, 150, 103, 174, 100, 41, 167, 12, 247, 56, 117, 119, 233, 127, 181, 100, 121, 147, 176, 74, 58, 197],
    30: [1, 212, 246, 77, 73, 195, 192, 75, 98, 5, 70, 103, 177, 22, 217, 138, 51, 181, 246, 72, 25, 18, 46, 228, 74, 216, 195, 11, 106, 130, 150],
}

# ============================================================================
# Reed-Solomon decoder (B-M + Chien + Forney)
# ============================================================================

def rs_calc_syndromes(msg, nsym):
    """Calculate syndromes for a message with nsym EC symbols."""
    synd = [0] * nsym
    for i in range(nsym):
        synd[i] = gf_poly_eval(msg, EXP_TABLE[i])
    return synd

def rs_find_error_locator(synd, nsym):
    """Berlekamp-Massey algorithm to find error locator polynomial."""
    err_loc = [1]  # lambda(x)
    old_loc = [1]  # b(x)
    L = 0  # current length of shift register
    m = 1  # iteration count correction

    for i in range(nsym):
        # Compute discrepancy delta
        delta = synd[i]
        for j in range(1, L + 1):
            if j < len(err_loc):
                delta ^= gf_mul(err_loc[-(j+1)] if j < len(err_loc) else 0, synd[i - j])
        # Shift
        old_loc = old_loc + [0]

        if delta != 0:
            if 2 * L <= i:
                new_loc = gf_poly_add(old_loc, gf_poly_scale(err_loc, delta))
                L = i + 1 - L
                old_loc = gf_poly_scale(err_loc, gf_inv(delta))
                err_loc = new_loc
                m = 1
            else:
                err_loc = gf_poly_add(err_loc, gf_poly_scale(old_loc, delta))
                m += 1
    return err_loc, L

def rs_find_errors(err_loc, nmess):
    """Chien search: find error positions."""
    err_pos = []
    # err_loc should be evaluated from x^0 to x^(nmess-1)
    # We evaluate lambda(a^i) where a is primitive element
    err_loc_rev = list(reversed(err_loc))
    for i in range(nmess):
        if gf_poly_eval(err_loc_rev, EXP_TABLE[i]) == 0:
            err_pos.append(nmess - 1 - i)
    return err_pos

def rs_correct_msg(msg_in, nsym):
    """Correct errors in a message using Reed-Solomon decoding."""
    msg = list(msg_in)
    # Calculate syndromes
    synd = rs_calc_syndromes(msg, nsym)
    if all(s == 0 for s in synd):
        return msg[:-nsym]  # no errors

    # Find error locator polynomial
    err_loc, L = rs_find_error_locator(synd, nsym)

    if len(err_loc) - 1 != L:
        # BM failed, try to fix
        pass

    # Find error positions
    err_pos = rs_find_errors(err_loc, len(msg))
    if len(err_pos) != L:
        # Chien search mismatch
        if len(err_pos) < L:
            # Some errors not found, return as-is
            return msg[:-nsym]

    # Compute error evaluator polynomial
    # omega(x) = synd(x) * lambda(x) mod x^nsym
    synd_poly = [1] + synd  # Actually synd_poly should start with 1 for the multiplication
    # The syndrome polynomial S(x) = Sigma(s_i * x^i) from i=0 to nsym-1
    # But we need: Omega(x) = S(x)*Lambda(x) mod x^nsym
    # S(x) has coefficients: synd[0], synd[1], ..., synd[nsym-1]
    # We reverse: synd_poly represents s_0 + s_1*x + ...
    synd_poly_full = synd + [0]
    omega = gf_poly_mul(synd_poly_full, err_loc)
    # Truncate to degree < nsym
    if len(omega) > nsym:
        omega = omega[-nsym:]
    while len(omega) > 1 and omega[0] == 0:
        omega.pop(0)

    # Forney algorithm: compute error values
    # e_j = -X_j * Omega(X_j^-1) / Lambda'(X_j^-1)
    # where X_j = a^pos (a is primitive element)
    err_loc_deriv = []
    for i in range(1, len(err_loc), 2):
        err_loc_deriv.append(err_loc[i])
    # Pad with zeros for even positions
    if len(err_loc) % 2 == 0:
        err_loc_deriv = [0] * len(err_loc_deriv)
    # Simpler: Lambda'(x) = sum of odd-index coefficients of Lambda (since GF(2^n), even coefficients cancel)

    # Actually, for GF(256), the derivative is:
    # Lambda'(x) = sum(lambda_{2k+1} * x^{2k}) — all even-power terms drop out
    # So we only need odd-indexed coefficients
    deriv_coeffs = []
    for k in range(len(err_loc)):
        if k % 2 == 1:  # odd index
            deriv_coeffs.append(err_loc[-(k+1)])

    for pos in err_pos:
        x = EXP_TABLE[pos]  # X_j
        xi_inv = EXP_TABLE[255 - pos]  # X_j^(-1)

        # Omega(X_j^(-1))
        omega_val = gf_poly_eval(omega, xi_inv)

        # Lambda'(X_j^(-1))
        # Lambda'(x) = sum of odd-index coefficients evaluated at x
        deriv_val = 0
        for coef in deriv_coeffs:
            deriv_val = gf_mul(deriv_val, xi_inv) ^ coef

        if deriv_val == 0:
            continue

        # Error value
        err_val = gf_mul(omega_val, gf_inv(deriv_val))
        # Fix: actual error value = X_j * Omega(X_j^(-1)) / Lambda'(X_j^(-1))
        err_val = gf_mul(x, gf_mul(omega_val, gf_inv(deriv_val)))

        # Correct
        msg[-(pos + 1) if pos < len(msg) else 0] ^= err_val

    return msg[:-nsym]


# ============================================================================
# QR code format information decoding
# ============================================================================

# Format info XOR mask
FORMAT_MASK = 0x5412

# Precompute BCH(15,5) code table
# Generator polynomial: x^10 + x^8 + x^5 + x^4 + x^2 + x + 1 = 0x537
BCH_GEN = 0x537

def _bch_encode(data5):
    """Encode 5-bit data into 15-bit BCH code."""
    val = data5 << 10
    g = BCH_GEN
    # Polynomial division
    for i in range(4, -1, -1):
        if val & (1 << (i + 10)):
            val ^= g << i
    return (data5 << 10) | (val & 0x3FF)

# Precompute all 32 valid format codewords (before XOR with FORMAT_MASK)
FORMAT_CODE_TABLE = [_bch_encode(d) for d in range(32)]

def decode_format_info(fmt_raw):
    """Decode 15-bit format information.
    Returns (error_correction_level_index, mask_pattern_index) or None.
    EC level: 1=L, 0=M, 3=Q, 2=H
    """
    # Try both masked versions (some QR codes have this info in two places)
    best_dist = 16
    best_data = None
    for raw in [fmt_raw, fmt_raw ^ FORMAT_MASK]:
        for d in range(32):
            dist = (FORMAT_CODE_TABLE[d] ^ raw).bit_count()
            if dist < best_dist:
                best_dist = dist
                best_data = d
    if best_dist >= 3:
        return None
    # data bits: 0-1 = EC level, 2-4 = mask
    ec_level = best_data >> 3
    mask = best_data & 0x7
    return ec_level, mask


# ============================================================================
# QR code specification tables
# ============================================================================

# EC level codes for format info
# L=1, M=0, Q=3, H=2
EC_LEVELS = ['M', 'L', 'H', 'Q']  # index 0=M, 1=L, 2=H, 3=Q

# RS_BLOCK_TABLE (from qrcode base.py):
# Each version has 4 entries (L, M, Q, H).
# Each entry format:
#   (count, total, data) - single group
#   (count1, total1, data1, count2, total2, data2) - two groups
RS_BLOCK_TABLE = (
    # L                        M                        Q                        H
    (1, 26, 19),              (1, 26, 16),              (1, 26, 13),              (1, 26, 9),               # v1
    (1, 44, 34),              (1, 44, 28),              (1, 44, 22),              (1, 44, 16),              # v2
    (1, 70, 55),              (1, 70, 44),              (2, 35, 17),              (2, 35, 13),              # v3
    (1, 100, 80),             (2, 50, 32),              (2, 50, 24),              (4, 25, 9),               # v4
    (1, 134, 108),            (2, 67, 43),              (2, 33, 15, 2, 34, 16),   (2, 33, 11, 2, 34, 12),   # v5
    (2, 86, 68),              (4, 43, 27),              (4, 43, 19),              (4, 43, 15),              # v6
)

# Alignment pattern centers (module coordinates), indexed by version
# version 1 has no alignment patterns
ALIGNMENT_CENTERS = {
    2: [6, 18],
    3: [6, 22],
    4: [6, 26],
    5: [6, 30],
    6: [6, 34],
}

# Remainder bits per version
REMAINDER_BITS = {1: 0, 2: 7, 3: 7, 4: 7, 5: 7, 6: 7}

# Total modules per version
def total_modules(version):
    return 17 + 4 * version

# Character count bit lengths: (version_range, {mode: bits})
# mode 1=Numeric, 2=Alphanumeric, 4=Byte
CHAR_COUNT_BITS = {
    (1, 9): {1: 10, 2: 9, 4: 8},
    (10, 26): {1: 12, 2: 11, 4: 16},
    (27, 40): {1: 14, 2: 13, 4: 16},
}

def get_char_count_bits(version, mode):
    for (v1, v2), bits in CHAR_COUNT_BITS.items():
        if v1 <= version <= v2:
            return bits[mode]
    return 0

# Mask pattern functions: returns True if module at (row, col) should be flipped
def mask_pattern(n, row, col):
    if n == 0: return (row + col) % 2 == 0
    if n == 1: return row % 2 == 0
    if n == 2: return col % 3 == 0
    if n == 3: return (row + col) % 3 == 0
    if n == 4: return ((row // 2) + (col // 3)) % 2 == 0
    if n == 5: return (row * col) % 2 + (row * col) % 3 == 0
    if n == 6: return ((row * col) % 2 + (row * col) % 3) % 2 == 0
    if n == 7: return ((row + col) % 2 + (row * col) % 3) % 2 == 0
    return False

# Mode indicators (4 bits)
MODE_NUMERIC = 1      # 0001
MODE_ALPHANUMERIC = 2 # 0010
MODE_BYTE = 4         # 0100
MODE_TERMINATOR = 0   # 0000

# Alphanumeric character set
ALPHANUMERIC_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"


# ============================================================================
# Image processing utilities
# ============================================================================

def otsu_threshold(gray):
    """Compute Otsu's threshold for binarization."""
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    total = gray.size
    sum_all = np.dot(np.arange(256), hist)
    sum_b = 0
    w_b = 0
    max_var = 0
    best_t = 0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0 or w_b == total:
            continue
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / (total - w_b)
        var = w_b * (total - w_b) * (m_b - m_f) ** 2
        if var > max_var:
            max_var = var
            best_t = t
    return best_t

def binarize(gray):
    """Binarize grayscale image. Returns binary where 255=dark(module), 0=light(background)."""
    t = otsu_threshold(gray)
    # Detect if QR is dark-on-light or light-on-dark
    mean_dark = gray[gray <= t].mean() if np.any(gray <= t) else 0
    mean_light = gray[gray > t].mean() if np.any(gray > t) else 255
    dark_is_0 = mean_dark < mean_light
    if dark_is_0:
        binary = (gray <= t).astype(np.uint8) * 255
    else:
        binary = (gray > t).astype(np.uint8) * 255
    return binary


# ============================================================================
# Finder pattern detection
# ============================================================================

FinderPattern = namedtuple('FinderPattern', ['row', 'col', 'module_size'])

def detect_finder_patterns(binary):
    """Detect the three finder patterns in a binary QR code image.
    Returns list of 3 FinderPattern namedtuples, or raises exception.
    Binary: 255=dark(black module), 0=light(white background/module).
    """
    h, w = binary.shape
    candidates = []

    # Scan horizontal lines for 1:1:3:1:1 ratio (dark-light-dark-light-dark)
    # We look for runs of: dark-start, light, dark, light, dark-end
    for row in range(h):
        runs = []
        prev = binary[row, 0]
        cnt = 1
        for col in range(1, w):
            if binary[row, col] == prev:
                cnt += 1
            else:
                runs.append((int(prev), cnt))
                prev = binary[row, col]
                cnt = 1
        runs.append((int(prev), cnt))

        # Look for the pattern (dark, light, dark, light, dark)
        for i in range(len(runs) - 4):
            r0, r1, r2, r3, r4 = runs[i:i+5]
            if r0[0] != 255:  # must start with dark
                continue
            # Check ratio approximately 1:1:3:1:1
            ref = r0[1]
            if ref < 2:
                continue
            expected = [ref, ref, 3*ref, ref, ref]
            lengths = [r0[1], r1[1], r2[1], r3[1], r4[1]]
            if all(abs(lengths[j] - expected[j]) <= ref * 0.5 for j in range(5)):
                # Center of the finder pattern on this row
                center_col = sum(r[1] for r in runs[:i]) + r0[1] + r1[1] + r2[1] // 2
                module_size = sum(lengths) / 7.0
                candidates.append((row, center_col, module_size))

    if not candidates:
        raise ValueError("No finder pattern candidates found")

    # Cluster candidates into 3 finder patterns
    clusters = []
    used = [False] * len(candidates)

    for i in range(len(candidates)):
        if used[i]:
            continue
        cluster = [candidates[i]]
        used[i] = True
        for j in range(i + 1, len(candidates)):
            if used[j]:
                continue
            # Check if close to any candidate in current cluster
            for c in cluster:
                dist = np.sqrt((c[0] - candidates[j][0])**2 + (c[1] - candidates[j][1])**2)
                if dist < candidates[i][2] * 4:  # within ~4 modules
                    cluster.append(candidates[j])
                    used[j] = True
                    break
        clusters.append(cluster)

    # Sort clusters by size (largest first) and take top 3
    clusters.sort(key=len, reverse=True)
    if len(clusters) < 3:
        raise ValueError(f"Only found {len(clusters)} finder pattern clusters, need 3")

    # Compute center of each cluster
    finders = []
    for cluster in clusters[:3]:
        rows = [c[0] for c in cluster]
        cols = [c[1] for c in cluster]
        sizes = [c[2] for c in cluster]
        r = int(np.mean(rows))
        c = int(np.mean(cols))
        ms = np.mean(sizes)
        finders.append(FinderPattern(r, c, ms))

    # Sort finders: TL, TR, BL
    # TL has smallest sum of coordinates, TR has largest col, BL has largest row
    # Sort by (row + col), first is TL
    finders.sort(key=lambda f: f.row + f.col)

    if len(finders) == 3:
        # Ensure correct ordering: f0=TL, f1=BL (larger row), f2=TR (larger col)
        # After sorting by row+col: the second is either TR or BL
        # TR has smaller row, BL has larger row
        if finders[1].row > finders[2].row:
            finders[1], finders[2] = finders[2], finders[1]
        # Now f0=TL, f1=TR, f2=BL
    else:
        raise ValueError("Expected exactly 3 finder patterns")

    return finders


# ============================================================================
# Module grid construction
# ============================================================================

def estimate_version(finders):
    """Estimate QR code version from finder patterns."""
    tl, tr, bl = finders
    # Distance between TL and TR finder centers
    dx = tr.col - tl.col
    dy = tr.row - tl.row
    dist_tr = np.sqrt(dx**2 + dy**2)
    # Module size
    module_size = (tl.module_size + tr.module_size + bl.module_size) / 3.0
    # Modules between TL(3,3) and TR(size-4,3) = size - 7
    modules_between = round(dist_tr / module_size)
    size = modules_between + 7
    # Version: size = 17 + 4 * version
    version = round((size - 17) / 4)
    version = max(1, min(6, version))
    return version, module_size

def get_module(binary, r, c, module_size):
    """Sample a single module from the binary image at the given pixel position."""
    # Take average in a small window around the expected position
    half = max(1, int(module_size / 3))
    r0 = max(0, int(r - half))
    r1 = min(binary.shape[0], int(r + half + 1))
    c0 = max(0, int(c - half))
    c1 = min(binary.shape[1], int(c + half + 1))
    region = binary[r0:r1, c0:c1]
    if region.size == 0:
        return 0
    # If majority of pixels are dark, module is dark (True = 1 bit in QR terms)
    dark_ratio = np.sum(region == 255) / region.size
    return 1 if dark_ratio > 0.5 else 0

def build_module_grid(binary, finders, version, module_size):
    """Build a 2D array of module values (0=white, 1=black)."""
    tl, tr, bl = finders
    size = total_modules(version)

    # Compute the upper-left corner of the QR code in pixel coordinates
    # TL finder center is at module (3, 3)
    # So module (0, 0) in pixel space:
    origin_row = tl.row - 3 * module_size
    origin_col = tl.col - 3 * module_size

    # Also compute using TR and BL for more accurate module size
    # TR is at module (size-4, 3) = module (size-4, 3)
    tr_origin_col = tr.col - (size - 4) * module_size
    tr_origin_row = tr.row - 3 * module_size

    # BL is at module (3, size-4)
    bl_origin_col = bl.col - 3 * module_size
    bl_origin_row = bl.row - (size - 4) * module_size

    # Use averaged module sizes for better accuracy
    dx_tr = (tr.col - tl.col) / (size - 7.0)
    dy_bl = (bl.row - tl.row) / (size - 7.0)

    # Module (0, 0) position
    o_row = tl.row - 3 * dy_bl
    o_col = tl.col - 3 * dx_tr

    grid = np.zeros((size, size), dtype=np.uint8)

    for r in range(size):
        for c in range(size):
            pr = round(o_row + r * dy_bl)
            pc = round(o_col + c * dx_tr)
            # Clamp to image bounds
            pr = max(0, min(binary.shape[0] - 1, pr))
            pc = max(0, min(binary.shape[1] - 1, pc))
            grid[r, c] = get_module(binary, pr, pc, module_size)

    return grid


# ============================================================================
# Read format info from module grid
# ============================================================================

def read_format_info(grid):
    """Read the 15-bit format information from the QR code grid.
    Format info is stored in two places:
    - Around the top-left finder pattern
    - Split between top-right and bottom-left
    We read both and use majority voting or closest match.
    """
    size = grid.shape[0]

    # First copy: around top-left finder
    bits1 = []
    # Horizontal strip below TL finder (row 8, cols 0-7)
    for c in range(6):
        bits1.append(grid[8, c])
    bits1.append(grid[8, 7])
    bits1.append(grid[8, 8])
    bits1.append(grid[7, 8])
    # Vertical strip to the right of TL finder (cols 8, rows 5-0)
    for r in range(5, -1, -1):
        bits1.append(grid[r, 8])

    # Second copy
    bits2 = []
    # Below TR finder: row 8, cols size-7 to size-1
    for c in range(size - 1, size - 8, -1):
        bits2.append(grid[8, c])
    # Right of BL finder: col 8, rows size-6 to size-1
    for r in range(size - 1, size - 8, -1):
        bits2.append(grid[r, 8])

    # Convert bit lists to integer
    def bits_to_int(bits):
        val = 0
        for b in bits:
            val = (val << 1) | int(b)
        return val

    fmt1 = bits_to_int(bits1)
    fmt2 = bits_to_int(bits2)

    # Decode both, prefer the one with lower Hamming distance
    # First decode each
    result1 = decode_format_info(fmt1)
    result2 = decode_format_info(fmt2)

    if result1 and result2:
        if result1 == result2:
            return result1
        # Choose the one that matches better
        # Re-encode and check distance
        encoded1 = FORMAT_CODE_TABLE[result1[0] * 8 + result1[1]]
        encoded2 = FORMAT_CODE_TABLE[result2[0] * 8 + result2[1]]
        dist1 = min((encoded1 ^ fmt1).bit_count(), ((encoded1 ^ FORMAT_MASK) ^ fmt1).bit_count())
        dist2 = min((encoded2 ^ fmt2).bit_count(), ((encoded2 ^ FORMAT_MASK) ^ fmt2).bit_count())
        return result1 if dist1 <= dist2 else result2
    return result1 or result2


# ============================================================================
# Decode data from QR code grid
# ============================================================================

def is_function_module(r, c, version):
    """Check if a module at (r, c) is a function module (not data)."""
    size = total_modules(version)

    # Finder patterns: 7x7 at the three corners
    if r <= 6 and c <= 6:
        return True
    if r <= 6 and c >= size - 7:
        return True
    if r >= size - 7 and c <= 6:
        return True

    # Separators: 1-module border around finders
    if (r == 7 and c <= 7) or (c == 7 and r <= 6):
        return True
    if (r == 7 and c >= size - 8) or (c == size - 8 and r <= 6):
        return True
    if (r == size - 8 and c <= 7) or (c == 7 and r >= size - 7):
        return True

    # Timing patterns
    if r == 6 and 8 <= c <= size - 9:
        return True
    if c == 6 and 8 <= r <= size - 9:
        return True

    # Format info strips (two copies)
    # Copy 1: around TL
    if r == 8 and c <= 8:
        return True
    if c == 8 and r <= 7:
        return True
    # Copy 2: split between TR / BL
    if r == 8 and c >= size - 8:
        return True
    if c == 8 and r >= size - 7:
        return True

    # Dark module
    if r == 4 * version + 9 and c == 8:
        return True

    # Alignment patterns (version >= 2), skip overlaps with finder regions
    if version >= 2:
        centers = ALIGNMENT_CENTERS.get(version, [])
        for ar in centers:
            for ac in centers:
                al_r0, al_r1 = ar - 2, ar + 2
                al_c0, al_c1 = ac - 2, ac + 2
                # Skip if overlaps finder/seperator regions (rows/cols 0-8 and rows/cols size-9..size-1)
                if al_r0 <= 8 and al_c0 <= 8:
                    continue
                if al_r0 <= 8 and al_c1 >= size - 9:
                    continue
                if al_r1 >= size - 9 and al_c0 <= 8:
                    continue
                if abs(r - ar) <= 2 and abs(c - ac) <= 2:
                    return True

    # Version info (for version >= 7, not in our scope)

    return False

def read_data_modules(grid, version):
    """Read data modules from the QR grid in zigzag order.
    Returns list of bits (0 or 1).
    """
    size = total_modules(version)
    bits = []
    # Mask to track function modules
    module_is_function = np.zeros((size, size), dtype=bool)
    for r in range(size):
        for c in range(size):
            module_is_function[r, c] = is_function_module(r, c, version)

    # Start from bottom-right, move upward in 2-column strips
    # Pattern:
    # Column pairs iterate rightward from right edge
    # Within each pair, scan right-left-right-left (zigzag vertically)
    # Skip column 6 (timing pattern)
    c = size - 1
    upward = True
    while c > 0:
        if c == 6:
            c -= 1  # skip timing pattern column
            continue
        # In each column pair, scan c and c-1
        col_range = [c, c - 1]  # always right column first
        r_range = range(size - 1, -1, -1) if upward else range(size)

        for r in r_range:
            for cc in col_range:
                if not module_is_function[r, cc]:
                    bits.append(int(grid[r, cc]))

        upward = not upward
        c -= 2

    return bits


# ============================================================================
# Data decoding
# ============================================================================

class BitBuffer:
    """Bit buffer for reading variable-length bit sequences."""
    def __init__(self, bits):
        self.bits = list(bits)
        self.pos = 0

    def read(self, n):
        if self.pos + n > len(self.bits):
            raise ValueError(f"Bit buffer overflow: need {n} bits, only {len(self.bits) - self.pos} left")
        val = 0
        for i in range(n):
            val = (val << 1) | self.bits[self.pos + i]
        self.pos += n
        return val

    def remaining(self):
        return len(self.bits) - self.pos

def decode_numeric(buf, count):
    """Decode numeric mode data."""
    result = []
    while count >= 3:
        v = buf.read(10)
        result.append(str(v // 100))
        result.append(str((v // 10) % 10))
        result.append(str(v % 10))
        count -= 3
    if count == 2:
        v = buf.read(7)
        result.append(str(v // 10))
        result.append(str(v % 10))
    elif count == 1:
        v = buf.read(4)
        result.append(str(v))
    return ''.join(result)

def decode_alphanumeric(buf, count):
    """Decode alphanumeric mode data."""
    result = []
    while count >= 2:
        v = buf.read(11)
        result.append(ALPHANUMERIC_CHARS[v // 45])
        result.append(ALPHANUMERIC_CHARS[v % 45])
        count -= 2
    if count == 1:
        v = buf.read(6)
        result.append(ALPHANUMERIC_CHARS[v])
    return ''.join(result)

def decode_byte(buf, count):
    """Decode byte mode data."""
    result = bytearray()
    for _ in range(count):
        b = buf.read(8)
        result.append(b)
    return bytes(result)

def decode_data(bits, version):
    """Decode the data bits into a string.
    Returns the decoded string.
    """
    buf = BitBuffer(bits)

    # Read mode indicator (4 bits)
    mode = buf.read(4)

    result = bytearray()

    while mode != MODE_TERMINATOR:
        if mode == MODE_BYTE:
            # Read character count
            cc_bits = get_char_count_bits(version, MODE_BYTE)
            count = buf.read(cc_bits)
            result.extend(decode_byte(buf, count))
        elif mode == MODE_NUMERIC:
            cc_bits = get_char_count_bits(version, MODE_NUMERIC)
            count = buf.read(cc_bits)
            result.extend(decode_numeric(buf, count).encode('ascii'))
        elif mode == MODE_ALPHANUMERIC:
            cc_bits = get_char_count_bits(version, MODE_ALPHANUMERIC)
            count = buf.read(cc_bits)
            result.extend(decode_alphanumeric(buf, count).encode('ascii'))
        elif mode == 0:  # terminator
            break
        elif mode == 3:  # Structured Append
            # Skip 4 bits for position and 4 bits for total
            buf.read(8)
        elif mode in (5, 6):  # FNC1 first/second position
            # Skip FNC1 indicator
            pass
        elif mode == 7:  # ECI
            # Skip ECI assignment
            cc = buf.read(8)
            pass
        else:
            # Unknown mode, stop
            break

        # Check if we have enough bits for another mode indicator
        if buf.remaining() < 4:
            break

        # Read next mode indicator
        mode = buf.read(4)

    # Try to decode the result as UTF-8, fall back to Latin-1
    try:
        return bytes(result).decode('utf-8')
    except UnicodeDecodeError:
        try:
            return bytes(result).decode('latin-1')
        except:
            return bytes(result).decode('utf-8', errors='replace')


# ============================================================================
# RS block handling
# ============================================================================

def get_rs_blocks_info(version, ec_level_idx):
    """Get Reed-Solomon block info for given version and EC level.
    ec_level_idx: 0=M, 1=L, 2=H, 3=Q
    Returns list of (num_blocks, total_codewords, data_codewords) per group.
    """
    # Format info EC codes: 0=M, 1=L, 2=H, 3=Q
    # RS_BLOCK_TABLE order: L, M, Q, H (offsets 0,1,2,3)
    EC_TO_RS = {0: 1, 1: 0, 2: 3, 3: 2}  # M→1, L→0, H→3, Q→2
    offset = EC_TO_RS[ec_level_idx]
    raw = RS_BLOCK_TABLE[(version - 1) * 4 + offset]

    groups = []
    i = 0
    while i < len(raw):
        count = raw[i]
        total = raw[i + 1]
        data = raw[i + 2]
        groups.append((count, total, data))
        i += 3

    return groups

def interleave_blocks(codewords, groups):
    """De-interleave codewords into blocks.
    Returns list of lists, each inner list = [data..., ec...] for one block.
    """
    # First pass: compute block sizes
    blocks = []
    for count, total, data in groups:
        for _ in range(count):
            blocks.append({'data': [], 'ec': [], 'total': total, 'data_count': data,
                           'ec_count': total - data})

    # Interleaved data: first byte of each block, then second byte, etc.
    pos = 0
    # Data bytes
    max_data = max(b['data_count'] for b in blocks)
    for byte_idx in range(max_data):
        for b in blocks:
            if byte_idx < b['data_count']:
                b['data'].append(codewords[pos])
                pos += 1

    # EC bytes
    max_ec = max(b['ec_count'] for b in blocks)
    for byte_idx in range(max_ec):
        for b in blocks:
            if byte_idx < b['ec_count']:
                b['ec'].append(codewords[pos])
                pos += 1

    return blocks


# ============================================================================
# Main decode function
# ============================================================================

def decode_qr(image_path):
    """Decode a QR code from an image file.
    Returns the decoded string.
    """
    # 1. Load and preprocess image
    img = Image.open(image_path).convert('L')
    gray = np.array(img, dtype=np.uint8)

    # 2. Binarize
    binary = binarize(gray)

    # 3. Detect finder patterns
    try:
        finders = detect_finder_patterns(binary)
    except ValueError as e:
        raise ValueError(f"Finder pattern detection failed: {e}")

    # 4. Estimate version and module size
    version, module_size = estimate_version(finders)

    # 5. Build module grid
    grid = build_module_grid(binary, finders, version, module_size)

    # 6. Read format info
    fmt = read_format_info(grid)
    if fmt is None:
        raise ValueError("Failed to decode format information")
    ec_level_idx, mask_idx = fmt
    ec_level_name = EC_LEVELS[ec_level_idx]

    # 7. Read data modules (before unmasking)
    raw_bits = read_data_modules(grid, version)
    size = total_modules(version)

    # Apply mask
    pos = 0
    # Build a list of (bit, row, col) for mask application
    bits_info = []
    # Re-read with positions (we already know the order from read_data_modules)
    c = size - 1
    upward = True
    while c > 0:
        if c == 6:
            c -= 1
            continue
        col_range = [c, c - 1]  # always right column first
        r_range = range(size - 1, -1, -1) if upward else range(size)

        for r in r_range:
            for cc in col_range:
                if not is_function_module(r, cc, version):
                    use_mask = mask_pattern(mask_idx, r, cc)
                    bit_val = int(grid[r, cc]) ^ (1 if use_mask else 0)
                    bits_info.append(bit_val)

        upward = not upward
        c -= 2

    # 8. Convert bits to codewords (8 bits per byte)
    codewords = []
    for i in range(0, len(bits_info) - 7, 8):
        byte_val = 0
        for j in range(8):
            if i + j < len(bits_info):
                byte_val = (byte_val << 1) | bits_info[i + j]
        codewords.append(byte_val)

    # 9. Get RS block info and de-interleave
    rs_groups = get_rs_blocks_info(version, ec_level_idx)
    blocks = interleave_blocks(codewords, rs_groups)

    # 10. Error correct each block
    data_codewords = []
    for b in blocks:
        msg = b['data'] + b['ec']
        corrected = rs_correct_msg(msg, b['ec_count'])
        data_codewords.extend(corrected)

    # 11. Convert data codewords back to bits
    data_bits = []
    for cw in data_codewords:
        for i in range(7, -1, -1):
            data_bits.append((cw >> i) & 1)

    # 12. Decode data
    result = decode_data(data_bits, version)
    return result


# ============================================================================
# CLI
# ============================================================================

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python qrdecoder.py <image_path>")
        sys.exit(1)
    result = decode_qr(sys.argv[1])
    print(result)
