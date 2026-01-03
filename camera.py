import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

# --------------------------------------------------
# 1. PAGE CONFIG
# --------------------------------------------------
st.set_page_config(page_title="AI Vision Pro - Simple", layout="wide")

# --------------------------------------------------
# 2. THEME (SAME AS BEFORE)
# --------------------------------------------------
if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

theme = st.sidebar.radio("🎨 Theme", ["Dark", "Light"])

if theme == "Dark":
    bg, side, text = "#0f172a", "#1e293b", "white"
else:
    bg, side, text = "#f8fafc", "#e2e8f0", "#020617"

st.markdown(
    f"""
    <style>
    .stApp {{ background: {bg}; color: {text}; }}
    section[data-testid="stSidebar"] {{ background-color: {side} !important; }}
    .stButton>button {{
        background: linear-gradient(45deg, #6366f1, #a855f7);
        color: white;
        border-radius: 10px;
        border: none;
        width: 100%;
        font-weight: bold;
    }}
    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# 3. SIDEBAR MENU (SAME UI)
# --------------------------------------------------
st.sidebar.title("📸 AI Camera Menu")

if "mode" not in st.session_state:
    st.session_state.mode = "Simple Camera"

if st.sidebar.button("📷 Simple Camera"):
    st.session_state.mode = "Simple Camera"

if st.sidebar.button("🔍 Face Detection"):
    st.session_state.mode = "Face Detection"

if st.sidebar.button("🤖 Auto Capture"):
    st.session_state.mode = "Auto Capture"
    st.session_state.captured_image = None

active_mode = st.session_state.mode
st.sidebar.subheader(f"Current Mode: {active_mode}")

# --------------------------------------------------
# 4. STATE (SIMPLE)
# --------------------------------------------------
if "captured_image" not in st.session_state:
    st.session_state.captured_image = None

# --------------------------------------------------
# 5. FACE MODEL (ONCE)
# --------------------------------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# --------------------------------------------------
# 6. MAIN UI
# --------------------------------------------------
st.title(f"AI Vision - {active_mode}")
stframe = st.empty()

# Button
if active_mode != "Auto Capture":
    capture = st.button("📸 Click to Capture Photo")
else:
    capture = False
    st.info("🤖 Auto Mode: Face detect hote hi photo capture ho jayegi!")

# --------------------------------------------------
# 7. CAMERA (NO WHILE LOOP = FAST)
# --------------------------------------------------
if st.session_state.captured_image is None:

    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()

    if ret:
        frame = cv2.flip(frame, 1)

        if active_mode in ["Face Detection", "Auto Capture"]:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (168, 85, 247),
                    3
                )

            if active_mode == "Auto Capture" and len(faces) > 0:
                st.session_state.captured_image = frame.copy()
                st.balloons()

        if capture:
            st.session_state.captured_image = frame.copy()

        stframe.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

# --------------------------------------------------
# 8. RESULT & DOWNLOAD
# --------------------------------------------------
if st.session_state.captured_image is not None:
    st.subheader("✅ Photo Captured")

    final_rgb = cv2.cvtColor(
        st.session_state.captured_image,
        cv2.COLOR_BGR2RGB
    )

    st.image(final_rgb)

    buf = io.BytesIO()
    Image.fromarray(final_rgb).save(buf, format="PNG")

    st.download_button(
        "📥 Download Photo",
        buf.getvalue(),
        file_name="ai_vision_pro.png",
        mime="image/png"
    )

    if st.button("🔄 Restart Camera"):
        st.session_state.captured_image = None
        st.experimental_rerun()
