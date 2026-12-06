
import cv2

IMAGE_PATH = r"C:\Users\oms70\OneDrive\Desktop\Quishshield\test_qr_poster.png"

image = cv2.imread(IMAGE_PATH)

if image is None:
    print("ERROR: Could not load image.")
    raise SystemExit(1)

detector = cv2.QRCodeDetector()

# Different image-processing approaches
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

_, binary = cv2.threshold(
    gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

enhanced = cv2.createCLAHE(
    clipLimit=2.0, tileGridSize=(8, 8)
).apply(gray)

images_to_test = {
    "Original": image,
    "Grayscale": gray,
    "Otsu threshold": binary,
    "Enhanced contrast": enhanced,
}

print("\nQUISHSHIELD — QR PREPROCESSING TEST")

for name, processed in images_to_test.items():
    enlarged = cv2.resize(
        processed,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    data, points, straight = detector.detectAndDecode(enlarged)

    print(f"\n{name}:")
    print("Decoded:", bool(data))
    print("Content:", repr(data) if data else "No content decoded")

print("\nDiagnostic completed. No production files were modified.")
