"""Test QR code decoder on all test images."""
import sys
sys.path.insert(0, '/Users/zhangji/adhoc/qrcode_test_dc')

from qrdecoder import decode_qr
import os

test_dir = '/Users/zhangji/adhoc/qrcode_test_dc/test_data'

for fname in ['1.png', '2.png', '3.png', '4.jpg']:
    path = os.path.join(test_dir, fname)
    print(f"\n{'='*60}")
    print(f"Testing: {fname}")
    try:
        result = decode_qr(path)
        print(f"SUCCESS: {repr(result)}")
    except Exception as e:
        import traceback
        print(f"FAILED: {e}")
        traceback.print_exc()
