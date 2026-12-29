import sys
import cv2
import time
import sqlite3
import streamlit as st
import pandas as pd

from pathlib import Path
from datetime import datetime

# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Add project root to Python path
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# ============================================================
# PROJECT FILE PATHS
# ============================================================

DATABASE_PATH = PROJECT_DIR / "events.db"
EVENTS_FOLDER = PROJECT_DIR / "events"
VIDEO_PATH = PROJECT_DIR / "videos" / "test_video.mp4"
MODEL_PATH = PROJECT_DIR / "models" / "yolo11n.pt"

EVENTS_FOLDER.mkdir(exist_ok=True)

# ============================================================
# PROJECT MODULES
# ============================================================

from alerts.alert_manager import AlertManager
from database.event_database import EventDatabase


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="IBVAP-FRESH Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# IMPORT YOLO
# ============================================================

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except Exception:
    YOLO_AVAILABLE = False


# ============================================================
# SESSION STATE
# ============================================================

if "live_running" not in st.session_state:
    st.session_state.live_running = False

if "live_cap" not in st.session_state:
    st.session_state.live_cap = None

if "live_model" not in st.session_state:
    st.session_state.live_model = None

if "live_previous_time" not in st.session_state:
    st.session_state.live_previous_time = time.time()

if "live_total_frames" not in st.session_state:
    st.session_state.live_total_frames = 0

if "live_object_count" not in st.session_state:
    st.session_state.live_object_count = 0

if "live_intrusion_count" not in st.session_state:
    st.session_state.live_intrusion_count = 0

if "alert_manager" not in st.session_state:
    st.session_state.alert_manager = AlertManager(
        cooldown_seconds=5
    )

if "event_database" not in st.session_state:
    st.session_state.event_database = EventDatabase(
        str(DATABASE_PATH)
    )

if "fence_points" not in st.session_state:
    st.session_state.fence_points = [
        [1500, 400],
        [1000, 1200]
    ]


# ============================================================
# DATABASE FUNCTIONS
# ============================================================

def get_database_connection():
    if not DATABASE_PATH.exists():
        return None

    try:
        connection = sqlite3.connect(
            DATABASE_PATH,
            check_same_thread=False
        )
        return connection
    except Exception:
        return None


def load_intrusion_events():
    connection = get_database_connection()

    if connection is None:
        return pd.DataFrame()

    try:
        query = """
        SELECT
            event_id,
            object_name,
            track_id,
            confidence,
            event_type,
            camera_id,
            event_time,
            evidence_path
        FROM intrusion_events
        ORDER BY event_id DESC
        """

        df = pd.read_sql_query(
            query,
            connection
        )

        connection.close()

        return df

    except Exception:
        connection.close()
        return pd.DataFrame()


def load_anpr_results():
    connection = get_database_connection()

    if connection is None:
        return pd.DataFrame()

    try:
        query = """
        SELECT
            anpr_id,
            plate_text,
            raw_text,
            is_valid,
            camera_id,
            track_id,
            detection_time
        FROM anpr_results
        ORDER BY anpr_id DESC
        """

        df = pd.read_sql_query(
            query,
            connection
        )

        connection.close()

        return df

    except Exception:
        connection.close()
        return pd.DataFrame()


# ============================================================
# EVIDENCE PATH RESOLVER
# ============================================================

def resolve_evidence_path(evidence_path):

    if evidence_path is None:
        return None

    if str(evidence_path).strip() == "":
        return None

    path = Path(str(evidence_path))

    # Absolute path
    if path.is_absolute():
        if path.exists():
            return path

    # Relative path
    relative_path = PROJECT_DIR / path

    if relative_path.exists():
        return relative_path

    # events/filename.jpg
    events_path = EVENTS_FOLDER / path.name

    if events_path.exists():
        return events_path

    # Filename only
    filename_path = EVENTS_FOLDER / path.name

    if filename_path.exists():
        return filename_path

    return None


# ============================================================
# DRAW VIRTUAL FENCE
# ============================================================

def draw_virtual_fence(
    frame,
    x1,
    y1,
    x2,
    y2,
    color=(0, 0, 255),
    thickness=4
):

    # Normalize coordinates
    left = min(int(x1), int(x2))
    right = max(int(x1), int(x2))

    top = min(int(y1), int(y2))
    bottom = max(int(y1), int(y2))

    cv2.rectangle(
        frame,
        (left, top),
        (right, bottom),
        color,
        thickness
    )

    cv2.putText(
        frame,
        "RESTRICTED ZONE",
        (
            left,
            max(top - 15, 25)
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    # Show coordinates on video
    coordinate_text = (
        f"({left},{top}) -> ({right},{bottom})"
    )

    cv2.putText(
        frame,
        coordinate_text,
        (
            left,
            min(bottom + 30, frame.shape[0] - 10)
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2
    )

    cv2.putText(
        frame,
        f"Resolution: {frame.shape[1]} x {frame.shape[0]}",
        (30, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    return frame


# ============================================================
# CHECK INTRUSION
# ============================================================

def check_intrusion(
    object_x1,
    object_y1,
    object_x2,
    object_y2,
    fence_x1,
    fence_y1,
    fence_x2,
    fence_y2
):
    """
    Robust virtual fence detection.

    Intrusion is detected when the object's bounding box
    overlaps the restricted zone.
    """

    # Normalize fence coordinates
    fence_left = min(fence_x1, fence_x2)
    fence_right = max(fence_x1, fence_x2)

    fence_top = min(fence_y1, fence_y2)
    fence_bottom = max(fence_y1, fence_y2)

    # Normalize object coordinates
    object_left = min(object_x1, object_x2)
    object_right = max(object_x1, object_x2)

    object_top = min(object_y1, object_y2)
    object_bottom = max(object_y1, object_y2)

    # Check rectangle overlap
    horizontal_overlap = (
        object_right >= fence_left
        and
        object_left <= fence_right
    )

    vertical_overlap = (
        object_bottom >= fence_top
        and
        object_top <= fence_bottom
    )

    return (
        horizontal_overlap
        and
        vertical_overlap
    )


# ============================================================
# LOAD YOLO MODEL
# ============================================================

@st.cache_resource
def load_yolo_model():

    if not YOLO_AVAILABLE:
        return None

    if not MODEL_PATH.exists():
        return None

    try:
        model = YOLO(str(MODEL_PATH))
        return model
    except Exception:
        return None


# ============================================================
# START LIVE VIDEO
# ============================================================

def start_live_video():

    if st.session_state.live_cap is None:

        cap = cv2.VideoCapture(
            str(VIDEO_PATH)
        )

        if not cap.isOpened():
            return False

        st.session_state.live_cap = cap

    st.session_state.live_running = True

    return True


# ============================================================
# STOP LIVE VIDEO
# ============================================================

def stop_live_video():

    st.session_state.live_running = False

    if st.session_state.live_cap is not None:

        try:
            st.session_state.live_cap.release()
        except Exception:
            pass

    st.session_state.live_cap = None


# ============================================================
# PROCESS ONE LIVE FRAME
# ============================================================

def process_live_frame(
    model,
    fence_x1,
    fence_y1,
    fence_x2,
    fence_y2,
    confidence_threshold
):

    cap = st.session_state.live_cap

    if cap is None:
        return None, 0, 0, 0

    success, frame = cap.read()

    # Restart video when it reaches the end
    if not success:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            0
        )

        success, frame = cap.read()

        if not success:
            return None, 0, 0, 0

    st.session_state.live_total_frames += 1

    object_count = 0
    intrusion_count = 0

    # --------------------------------------------------------
    # YOLO TRACKING
    # --------------------------------------------------------

    if model is not None:

        try:

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=confidence_threshold,
                verbose=False
            )

            if results:

                result = results[0]

                if result.boxes is not None:

                    boxes = result.boxes

                    for box in boxes:

                        confidence = float(box.conf[0])

                        class_id = int(box.cls[0])

                        class_name = model.names[class_id]

                        print(
                            f"Detected: {class_name} | "
                            f"Confidence: {confidence:.2f}"
                        )

                        if confidence < confidence_threshold:
                            continue

                        x1, y1, x2, y2 = (
                            box.xyxy[0].tolist()
                        )

                        x1 = int(x1)
                        y1 = int(y1)
                        x2 = int(x2)
                        y2 = int(y2)

                        if box.id is not None:
                            track_id = int(
                                box.id[0]
                            )
                        else:
                            track_id = -1

                        object_count += 1

                        # ------------------------------------------------
                        # INTRUSION CHECK
                        # ------------------------------------------------

                        intrusion = check_intrusion(
                            x1,
                            y1,
                            x2,
                            y2,
                            fence_x1,
                            fence_y1,
                            fence_x2,
                            fence_y2
                        )

                        # ------------------------------------------------
                        # DEFAULT OBJECT COLOR
                        # ------------------------------------------------

                        # Every detected object is GREEN by default
                        box_color = (0, 255, 0)

                        status = "NORMAL"

                        # ------------------------------------------------
                        # INTRUSION DETECTED
                        # ------------------------------------------------

                        if intrusion:

                            intrusion_count += 1

                            # Intrusion object becomes RED
                            box_color = (0, 0, 255)

                            status = "INTRUSION"

                            # ========================================================
                            # SECURITY ALERT
                            # ========================================================

                            if track_id != -1:

                                try:

                                    alert_triggered = (
                                        st.session_state.alert_manager
                                        .trigger_intrusion_alert(
                                            track_id=track_id,
                                            object_name=class_name,
                                            confidence=confidence
                                        )
                                    )

                                    # ------------------------------------------------
                                    # Save evidence only when alert is triggered
                                    # ------------------------------------------------

                                    if alert_triggered:

                                        timestamp = datetime.now().strftime(
                                            "%Y%m%d_%H%M%S"
                                        )

                                        evidence_path = (
                                            EVENTS_FOLDER
                                            /
                                            f"intrusion_{timestamp}_ID{track_id}.jpg"
                                        )

                                        # Save evidence frame
                                        cv2.imwrite(
                                            str(evidence_path),
                                            frame
                                        )

                                        print(
                                            f"📸 Evidence saved: "
                                            f"{evidence_path.name}"
                                        )

                                        # Save database event
                                        event_id = (
                                            st.session_state.event_database
                                            .save_intrusion_event(
                                                object_name=class_name,
                                                track_id=track_id,
                                                confidence=confidence,
                                                camera_id="CAM-01",
                                                evidence_path=str(
                                                    evidence_path
                                                )
                                            )
                                        )

                                        print(
                                            f"🚨 Dashboard intrusion event: "
                                            f"{event_id}"
                                        )

                                except Exception as alert_error:

                                    print(
                                        "ALERT ERROR:",
                                        alert_error
                                    )
                            # ========================================================
                            # SECURITY ALERT
                            # ========================================================

                            if track_id != -1:

                                try:

                                    alert_triggered = (
                                        st.session_state.alert_manager
                                        .trigger_intrusion_alert(
                                            track_id=track_id,
                                            object_name=class_name,
                                            confidence=confidence
                                        )
                                    )

                                    # ------------------------------------------------
                                    # Save event only when cooldown allows alert
                                    # ------------------------------------------------

                                    if alert_triggered:

                                        timestamp = datetime.now().strftime(
                                            "%Y%m%d_%H%M%S"
                                        )

                                        evidence_path = (
                                            EVENTS_FOLDER
                                            /
                                            f"intrusion_{timestamp}_ID{track_id}.jpg"
                                        )

                                        # Save evidence frame
                                        cv2.imwrite(
                                            str(evidence_path),
                                            frame
                                        )

                                        print(
                                            f"📸 Evidence saved: "
                                            f"{evidence_path.name}"
                                        )

                                        # Save database event
                                        event_id = (
                                            st.session_state.event_database
                                            .save_intrusion_event(
                                                object_name=class_name,
                                                track_id=track_id,
                                                confidence=confidence,
                                                camera_id="CAM-01",
                                                evidence_path=str(
                                                    evidence_path
                                                )
                                            )
                                        )

                                        print(
                                            f"🚨 Dashboard intrusion event: "
                                            f"{event_id}"
                                        )

                                except Exception as alert_error:

                                    print(
                                        "ALERT ERROR:",
                                        alert_error
                                    )

                        # ------------------------------------------------
                        # DRAW OBJECT
                        # ------------------------------------------------

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            box_color,
                            2
                        )

                        label = (
                            f"ID {track_id} | "
                            f"{class_name} | "
                            f"{confidence:.2f}"
                        )

                        cv2.putText(
                            frame,
                            label,
                            (
                                x1,
                                max(y1 - 10, 20)
                            ),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            box_color,
                            2
                        )

                        if intrusion:

                            cv2.putText(
                                frame,
                                "!! INTRUSION !!",
                                (
                                    x1,
                                    min(
                                        y2 + 25,
                                        frame.shape[0] - 10
                                    )
                                ),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (0, 0, 255),
                                2
                            )

        except Exception as e:

            cv2.putText(
                frame,
                f"AI Error: {str(e)[:50]}",
                (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

    # --------------------------------------------------------
    # DRAW VIRTUAL FENCE
    # --------------------------------------------------------

    frame = draw_virtual_fence(
        frame,
        fence_x1,
        fence_y1,
        fence_x2,
        fence_y2
    )

    # --------------------------------------------------------
    # FPS
    # --------------------------------------------------------

    current_time = time.time()

    elapsed = (
        current_time
        - st.session_state.live_previous_time
    )

    fps = 1 / max(
        elapsed,
        0.001
    )

    st.session_state.live_previous_time = current_time

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    cv2.putText(
        frame,
        "IBVAP-FRESH | LIVE MONITORING",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (30, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Objects: {object_count}",
        (30, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    if intrusion_count > 0:

        cv2.putText(
            frame,
            "SECURITY ALERT",
            (30, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            3
        )

    return (
        frame,
        object_count,
        intrusion_count,
        fps
    )


# ============================================================
# TITLE
# ============================================================

st.title(
    "🛡️ IBVAP-FRESH"
)

st.subheader(
    "AI-Based Intelligent Video Analytics Platform"
)

st.caption(
    "Border Surveillance using Existing CCTV Infrastructure"
)

st.divider()


# ============================================================
# LOAD DATABASE DATA
# ============================================================

events = load_intrusion_events()
anpr_results = load_anpr_results()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title(
    "🛡️ IBVAP-FRESH"
)

st.sidebar.markdown(
    "### Surveillance Control Panel"
)

st.sidebar.divider()


# ============================================================
# LIVE MONITORING SWITCH
# ============================================================

live_monitoring = st.sidebar.checkbox(
    "🎥 Live Video Monitoring",
    value=False,
    key="live_monitoring_enabled"
)


# ============================================================
# EVENT FILTERS
# ============================================================

st.sidebar.markdown("---")

st.sidebar.header(
    "🔎 Event Filters"
)

if not events.empty:

    object_options = (
        ["All"]
        +
        sorted(
            events[
                "object_name"
            ]
            .dropna()
            .unique()
            .tolist()
        )
    )

    camera_options = (
        ["All"]
        +
        sorted(
            events[
                "camera_id"
            ]
            .dropna()
            .unique()
            .tolist()
        )
    )

else:

    object_options = ["All"]
    camera_options = ["All"]


selected_object = st.sidebar.selectbox(
    "Object Type",
    object_options,
    key="event_object_filter"
)

selected_camera = st.sidebar.selectbox(
    "Camera",
    camera_options,
    key="event_camera_filter"
)


# ============================================================
# FILTER EVENTS
# ============================================================

filtered_events = events.copy()

if not filtered_events.empty:

    if selected_object != "All":

        filtered_events = filtered_events[
            filtered_events[
                "object_name"
            ] == selected_object
        ]

    if selected_camera != "All":

        filtered_events = filtered_events[
            filtered_events[
                "camera_id"
            ] == selected_camera
        ]


# ============================================================
# DASHBOARD SUMMARY
# ============================================================

st.header(
    "📊 Surveillance Overview"
)

col1, col2, col3, col4 = st.columns(4)

with col1:

    total_events = len(events)

    st.metric(
        "Total Intrusions",
        total_events
    )

with col2:

    if not events.empty:
        unique_objects = events[
            "track_id"
        ].nunique()

    else:
        unique_objects = 0

    st.metric(
        "Tracked Objects",
        unique_objects
    )

with col3:

    if not events.empty:
        avg_confidence = (
            events["confidence"]
            .mean()
        )

        avg_confidence_text = (
            f"{avg_confidence:.2f}"
        )

    else:
        avg_confidence_text = "0.00"

    st.metric(
        "Avg Confidence",
        avg_confidence_text
    )

with col4:

    if not anpr_results.empty:

        total_plates = len(
            anpr_results
        )

    else:
        total_plates = 0

    st.metric(
        "ANPR Results",
        total_plates
    )


st.divider()


# ============================================================
# LIVE VIDEO MONITORING
# ============================================================

if live_monitoring:

    st.header(
        "🎥 Live Video Monitoring"
    )

    st.info(
        "Live CCTV analytics using YOLO + ByteTrack"
    )

    if not VIDEO_PATH.exists():

        st.error(
            f"Video not found:\n{VIDEO_PATH}"
        )

    elif not YOLO_AVAILABLE:

        st.error(
            "Ultralytics YOLO is not installed."
        )

    else:

        model = load_yolo_model()

        if model is None:

            st.error(
                f"YOLO model not found:\n{MODEL_PATH}"
            )

        else:

            # ------------------------------------------------
            # LIVE CONTROL
            # ------------------------------------------------

            control_col1, control_col2 = (
                st.columns(2)
            )

            with control_col1:

                start_live = st.button(
                    "▶ Start Live Monitoring",
                    type="primary",
                    use_container_width=True,
                    key="start_live_button"
                )

            with control_col2:

                stop_live = st.button(
                    "⏹ Stop Monitoring",
                    use_container_width=True,
                    key="stop_live_button"
                )

            if start_live:

                if start_live_video():

                    st.success(
                        "🟢 Live monitoring started"
                    )

                else:

                    st.error(
                        "❌ Unable to open video."
                    )

            if stop_live:

                stop_live_video()

                st.success(
                    "🔴 Live monitoring stopped"
                )

            st.divider()

            # ------------------------------------------------
            # FENCE SETTINGS
            # ------------------------------------------------

            st.subheader(
                "🛡️ Manageable Virtual Fence"
            )

            st.caption(
                "Adjust the restricted zone according to the camera view."
            )

            fence_col1, fence_col2 = (
                st.columns(2)
            )

            with fence_col1:

                fence_x1 = st.number_input(
                    "Fence X1",
                    min_value=0,
                    max_value=5000,
                    value=int(
                        st.session_state.fence_points[0][0]
                    ),
                    step=10,
                    key="fence_x1"
                )

                fence_y1 = st.number_input(
                    "Fence Y1",
                    min_value=0,
                    max_value=5000,
                    value=int(
                        st.session_state.fence_points[0][1]
                    ),
                    step=10,
                    key="fence_y1"
                )

            with fence_col2:

                fence_x2 = st.number_input(
                    "Fence X2",
                    min_value=0,
                    max_value=5000,
                    value=int(
                        st.session_state.fence_points[1][0]
                    ),
                    step=10,
                    key="fence_x2"
                )

                fence_y2 = st.number_input(
                    "Fence Y2",
                    min_value=0,
                    max_value=5000,
                    value=int(
                        st.session_state.fence_points[1][1]
                    ),
                    step=10,
                    key="fence_y2"
                )

            confidence_threshold = st.slider(
                "Detection Confidence",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.05,
                key="live_confidence"
            )

            # ------------------------------------------------
            # SAVE FENCE
            # ------------------------------------------------

            if st.button(
                "💾 Apply Fence Settings",
                use_container_width=True,
                key="apply_fence"
            ):

                st.session_state.fence_points = [
                    [fence_x1, fence_y1],
                    [fence_x2, fence_y2]
                ]

                st.success(
                    "✅ Virtual fence updated."
                )

                st.rerun()

            st.divider()

            # ------------------------------------------------
            # LIVE METRICS
            # ------------------------------------------------

            metric1, metric2, metric3, metric4 = (
                st.columns(4)
            )

            status_placeholder = metric1.empty()
            object_placeholder = metric2.empty()
            intrusion_placeholder = metric3.empty()
            fps_placeholder = metric4.empty()

            video_placeholder = st.empty()

            # ------------------------------------------------
            # STREAMLIT FRAGMENT
            # ------------------------------------------------

            try:

                fragment_available = True

                @st.fragment(
                    run_every="0.2s"
                )
                def live_video_fragment():

                    if not st.session_state.live_running:

                        status_placeholder.metric(
                            "Status",
                            "🔴 STOPPED"
                        )

                        return

                    frame, object_count, intrusion_count, fps = (
                        process_live_frame(
                            model,
                            fence_x1,
                            fence_y1,
                            fence_x2,
                            fence_y2,
                            confidence_threshold
                        )
                    )

                    if frame is None:

                        status_placeholder.metric(
                            "Status",
                            "🔴 ERROR"
                        )

                        return

                    frame_rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    video_placeholder.image(
                        frame_rgb,
                        channels="RGB",
                        use_container_width=True
                    )

                    status_placeholder.metric(
                        "Status",
                        "🟢 LIVE"
                    )

                    object_placeholder.metric(
                        "Objects",
                        object_count
                    )

                    intrusion_placeholder.metric(
                        "Intrusions",
                        intrusion_count
                    )

                    fps_placeholder.metric(
                        "FPS",
                        f"{fps:.1f}"
                    )

                live_video_fragment()

            except Exception:

                fragment_available = False

            if not fragment_available:

                st.warning(
                    "Your Streamlit version does not support "
                    "st.fragment(). Please update Streamlit."
                )


# ============================================================
# VIDEO ANALYSIS
# ============================================================

st.divider()

st.header(
    "📊 Video Analysis"
)

analysis_col1, analysis_col2 = (
    st.columns(2)
)

with analysis_col1:

    st.subheader(
        "🎞️ Input Video"
    )

    if VIDEO_PATH.exists():

        st.success(
            "Video file available"
        )

        st.write(
            f"**File:** `{VIDEO_PATH.name}`"
        )

        try:

            file_size_mb = (
                VIDEO_PATH.stat().st_size
                / (1024 * 1024)
            )

            st.write(
                f"**Size:** {file_size_mb:.2f} MB"
            )

        except Exception:

            pass

    else:

        st.error(
            "Video file not found."
        )


with analysis_col2:

    st.subheader(
        "🤖 AI Analysis"
    )

    if YOLO_AVAILABLE:

        st.success(
            "YOLO AI Engine: Available"
        )

    else:

        st.error(
            "YOLO AI Engine: Not Available"
        )

    if MODEL_PATH.exists():

        st.success(
            "YOLO Model: Available"
        )

    else:

        st.error(
            "YOLO Model: Missing"
        )


# ============================================================
# EVENT ANALYSIS
# ============================================================

st.subheader(
    "📈 Event Analytics"
)

if not events.empty:

    chart_data = (
        events[
            "object_name"
        ]
        .value_counts()
    )

    st.bar_chart(
        chart_data
    )

else:

    st.info(
        "No intrusion events available for analysis."
    )


# ============================================================
# INTRUSION EVENT LOG
# ============================================================

st.divider()

st.header(
    "🚨 Intrusion Event Log"
)

if filtered_events.empty:

    st.info(
        "No intrusion events found."
    )

else:

    display_columns = [
        "event_id",
        "object_name",
        "track_id",
        "confidence",
        "event_type",
        "camera_id",
        "event_time"
    ]

    display_df = filtered_events[
        display_columns
    ].copy()

    display_df["confidence"] = (
        display_df["confidence"]
        .round(2)
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# LATEST INTRUSION
# ============================================================

st.divider()

st.header(
    "📸 Latest Intrusion Evidence"
)

if not filtered_events.empty:

    latest_event = filtered_events.iloc[0]

    col1, col2 = st.columns(2)

    with col1:

        st.write(
            f"**Event ID:** {latest_event['event_id']}"
        )

        st.write(
            f"**Object:** {latest_event['object_name']}"
        )

        st.write(
            f"**Track ID:** {latest_event['track_id']}"
        )

        st.write(
            f"**Confidence:** "
            f"{latest_event['confidence']:.2f}"
        )

        st.write(
            f"**Camera:** {latest_event['camera_id']}"
        )

        st.write(
            f"**Time:** {latest_event['event_time']}"
        )

    with col2:

        evidence_path = resolve_evidence_path(
            latest_event[
                "evidence_path"
            ]
        )

        if evidence_path is not None:

            st.image(
                str(evidence_path),
                caption=(
                    f"Evidence - "
                    f"Event {latest_event['event_id']}"
                ),
                use_container_width=True
            )

        else:

            st.warning(
                "Evidence image not available."
            )


# ============================================================
# EVIDENCE INVESTIGATION
# ============================================================

st.divider()

st.header(
    "🔍 Evidence Investigation"
)

if not events.empty:

    evidence_col1, evidence_col2 = (
        st.columns(2)
    )

    with evidence_col1:

        evidence_object = st.selectbox(
            "Evidence Object",
            ["All"]
            +
            sorted(
                events[
                    "object_name"
                ]
                .dropna()
                .unique()
                .tolist()
            ),
            key="evidence_object_filter"
        )

    with evidence_col2:

        evidence_camera = st.selectbox(
            "Evidence Camera",
            ["All"]
            +
            sorted(
                events[
                    "camera_id"
                ]
                .dropna()
                .unique()
                .tolist()
            ),
            key="evidence_camera_filter"
        )

    evidence_df = events.copy()

    if evidence_object != "All":

        evidence_df = evidence_df[
            evidence_df[
                "object_name"
            ] == evidence_object
        ]

    if evidence_camera != "All":

        evidence_df = evidence_df[
            evidence_df[
                "camera_id"
            ] == evidence_camera
        ]

    evidence_df = evidence_df[
        evidence_df[
            "evidence_path"
        ].notna()
    ]

    st.write(
        f"Evidence records: {len(evidence_df)}"
    )

    if not evidence_df.empty:

        for _, row in evidence_df.head(10).iterrows():

            evidence_path = resolve_evidence_path(
                row["evidence_path"]
            )

            with st.expander(
                f"Event {row['event_id']} | "
                f"{row['object_name']} | "
                f"ID {row['track_id']} | "
                f"{row['event_time']}"
            ):

                info_col, image_col = (
                    st.columns(2)
                )

                with info_col:

                    st.write(
                        f"**Event ID:** {row['event_id']}"
                    )

                    st.write(
                        f"**Object:** {row['object_name']}"
                    )

                    st.write(
                        f"**Track ID:** {row['track_id']}"
                    )

                    st.write(
                        f"**Confidence:** "
                        f"{row['confidence']:.2f}"
                    )

                    st.write(
                        f"**Camera:** {row['camera_id']}"
                    )

                    st.write(
                        f"**Time:** {row['event_time']}"
                    )

                    st.write(
                        f"**Evidence:** "
                        f"`{row['evidence_path']}`"
                    )

                with image_col:

                    if evidence_path is not None:

                        st.image(
                            str(evidence_path),
                            use_container_width=True
                        )

                    else:

                        st.warning(
                            "Evidence file missing."
                        )

    else:

        st.info(
            "No evidence found."
        )

else:

    st.info(
        "No event records available."
    )


# ============================================================
# ANPR SECTION
# ============================================================

st.divider()

st.header(
    "🚗 Automatic Number Plate Recognition"
)

if anpr_results.empty:

    st.info(
        "No ANPR results available."
    )

else:

    anpr_col1, anpr_col2 = (
        st.columns(2)
    )

    with anpr_col1:

        plate_search = st.text_input(
            "🔎 Search Number Plate",
            key="plate_search"
        )

    with anpr_col2:

        anpr_camera_filter = st.selectbox(
            "Camera",
            ["All"]
            +
            sorted(
                anpr_results[
                    "camera_id"
                ]
                .dropna()
                .unique()
                .tolist()
            ),
            key="anpr_camera_filter"
        )

    filtered_anpr = (
        anpr_results.copy()
    )

    if plate_search.strip():

        filtered_anpr = filtered_anpr[
            filtered_anpr[
                "plate_text"
            ]
            .astype(str)
            .str.contains(
                plate_search.strip(),
                case=False,
                na=False
            )
        ]

    if anpr_camera_filter != "All":

        filtered_anpr = filtered_anpr[
            filtered_anpr[
                "camera_id"
            ] == anpr_camera_filter
        ]

    anpr_display_columns = [
        "anpr_id",
        "plate_text",
        "raw_text",
        "is_valid",
        "camera_id",
        "track_id",
        "detection_time"
    ]

    anpr_display = filtered_anpr[
        anpr_display_columns
    ].copy()

    anpr_display["is_valid"] = (
        anpr_display["is_valid"]
        .map(
            {
                1: "✅ Valid",
                0: "❌ Invalid"
            }
        )
    )

    st.dataframe(
        anpr_display,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# SYSTEM STATUS
# ============================================================

st.divider()

st.header(
    "⚙️ System Status"
)

status1, status2, status3, status4 = (
    st.columns(4)
)

with status1:

    if VIDEO_PATH.exists():

        st.success(
            "🎥 Video: OK"
        )

    else:

        st.error(
            "🎥 Video: Missing"
        )

with status2:

    if MODEL_PATH.exists():

        st.success(
            "🤖 YOLO: OK"
        )

    else:

        st.error(
            "🤖 YOLO: Missing"
        )

with status3:

    if DATABASE_PATH.exists():

        st.success(
            "🗄️ Database: OK"
        )

    else:

        st.error(
            "🗄️ Database: Missing"
        )

with status4:

    if EVENTS_FOLDER.exists():

        st.success(
            "📸 Evidence: OK"
        )

    else:

        st.error(
            "📸 Evidence: Missing"
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "IBVAP-FRESH | Intelligent Border Video Analytics Platform"
)

st.caption(
    "AI Detection • ByteTrack • Virtual Fence • "
    "Intrusion Detection • ANPR • Evidence Logging"
)