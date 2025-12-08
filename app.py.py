import streamlit as st
import requests
import io
from PIL import Image, ImageDraw, ImageFont

def draw_boxes(image: Image.Image, predictions):
    draw = ImageDraw.Draw(image)

    for pred in predictions:
        label = pred["class"]
        conf = pred.get("confidence", 0)
        x, y = pred["x"], pred["y"]
        w, h = pred["width"], pred["height"]

        # Calculate box coordinates
        left = x - w / 2
        top = y - h / 2
        right = x + w / 2
        bottom = y + h / 2

        # Draw rectangle
        draw.rectangle([(left, top), (right, bottom)], outline="red", width=3)

        # Draw label
        label_text = f"{label} ({conf:.2f})"
        draw.text((left, top - 10), label_text, fill="red")

    return image


# Roboflow Inference Settings
API_KEY = "fESURXCH0DsiWn9eNyAM"  # 🔑 Replace with your real key
PROJECT = "my-first-project-7d6kk"
VERSION = 1
URL = f"https://detect.roboflow.com/my-first-project-7d6kk/1?api_key=fESURXCH0DsiWn9eNyAM"

# Streamlit UI
st.set_page_config(page_title="Rose Color Detector", layout="centered")
st.title("🌹🌹  Rose Color-Specific Detection and Counting🌹🌹")
st.write("Upload an image of roses and detect each color")

uploaded_file = st.file_uploader("Upload a rose image", type=["jpg", "jpeg", "png"])

# Count objects per class
counts = {}
total = 0
confidences = []
if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="📷 Uploaded Image", use_column_width=True)

    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    buf.seek(0)

    with st.spinner("🔍 Detecting roses..."):
        response = requests.post(URL, files={"file": buf})

    if response.status_code == 200:
        data = response.json()
        detections = data.get("predictions", [])
        st.success("✅ Detection complete!")

        if detections:
            counts = {}
            for det in detections:
                label = det["class"]
                counts[label] = counts.get(label, 0) + 1
                total += 1

            st.subheader("Rose Color Counts")

            # 🧠 Draw boxes locally on the uploaded image
            annotated_image = draw_boxes(image.copy(), detections)

            if total > 0:
                st.write("**Color-wise Count:**")
                for label, count in counts.items():
                    st.write(f"- **{label.capitalize()}**: {count}")

                # Calculate average confidence
                confidences = [float(det.get("confidence", 0)) for det in detections]
                if confidences:
                    avg_confidence = sum(confidences) / len(confidences) * 100
                    st.subheader("🔢 Overall Model Confidence")
                    st.write(f"**{avg_confidence:.2f}%** average confidence across all detections")

                st.image(annotated_image, caption="📦 Roses Detection Result", use_column_width=True)

        else:
            st.warning("⚠️ No roses detected in the image.")
    else:
        st.error(f"❌ Detection failed: {response.status_code}")
