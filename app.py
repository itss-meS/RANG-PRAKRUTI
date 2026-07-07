"""
app.py
------
Streamlit front-end for "RangPrakruti".

Draw a rough sketch on the canvas and watch it turn into a colourised,
painterly image as you draw. Under the hood this can run either:

  - a real Pix2Pix conditional GAN (model.py), once you've trained one
    with train.py and dropped the checkpoint into models/, or
  - a classical OpenCV "Quick Demo" renderer (utils.quick_demo_render),
    which needs no training and works the instant you launch the app.

Run with:
    streamlit run app.py
"""

import hashlib
from pathlib import Path

import streamlit as st

from utils import (
    canvas_data_to_pil,
    checkpoint_available,
    is_canvas_blank,
    load_generator,
    make_sample_sketch,
    quick_demo_render,
    run_generator,
)

try:
    from streamlit_drawable_canvas import st_canvas
except ImportError:
    st_canvas = None


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RangPrakruti",
    page_icon="\U0001F3A8",
    layout="wide",
)

CSS_PATH = Path(__file__).parent / "assets" / "style.css"
if CSS_PATH.exists():
    st.markdown(f"<style>{CSS_PATH.read_text()}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_generator():
    """Loaded once per server process. Returns None if no checkpoint exists."""
    return load_generator()


def image_hash(image_data) -> str:
    return hashlib.md5(image_data.tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# Sidebar — controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        "<div class='hero-eyebrow'>STUDIO CONTROLS</div>"
        "<div style='font-family:Space Grotesk,sans-serif;font-weight:700;"
        "font-size:1.3rem;margin-bottom:1rem;'>\U0001F3A8 RangPrakruti</div>",
        unsafe_allow_html=True,
    )

    has_checkpoint = checkpoint_available()

    st.markdown("<span class='panel-label'>Engine</span>", unsafe_allow_html=True)
    engine_choice = st.radio(
        "Rendering engine",
        options=["Quick Demo (classical CV)", "Pix2Pix GAN (trained model)"],
        index=0 if not has_checkpoint else 1,
        label_visibility="collapsed",
        help=(
            "Quick Demo works instantly with no training. The Pix2Pix GAN "
            "option uses a real conditional GAN, but needs a checkpoint "
            "trained with train.py first (see README)."
        ),
    )
    use_gan = engine_choice.startswith("Pix2Pix") and has_checkpoint

    if engine_choice.startswith("Pix2Pix") and not has_checkpoint:
        st.warning(
            "No trained checkpoint found in `models/pix2pix_generator.pth`. "
            "Falling back to Quick Demo. Train a model with `train.py` to "
            "unlock the real GAN.",
            icon="\u26A0\uFE0F",
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<span class='panel-label'>Brush</span>", unsafe_allow_html=True)
    stroke_width = st.slider("Stroke width", 1, 25, 4)
    stroke_color = st.color_picker("Ink colour", "#1A1A1A")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<span class='panel-label'>Canvas</span>", unsafe_allow_html=True)
    canvas_size = st.select_slider("Canvas size (px)", options=[256, 320, 384, 448], value=320)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<span class='panel-label'>Mode</span>", unsafe_allow_html=True)
    auto_generate = st.checkbox("Auto-generate while drawing", value=True)
    load_sample = st.button("Load a sample sketch")
    clear_canvas = st.button("Clear canvas")

    st.markdown("<br><hr>", unsafe_allow_html=True)
    dot_class = "status-dot" if use_gan else "status-dot demo"
    engine_label = "PIX2PIX-GAN \u2014 LOADED" if use_gan else "QUICK DEMO \u2014 CLASSICAL CV"
    st.markdown(
        f"<div class='status-tag'><span class='{dot_class}'></span>{engine_label}</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class='hero-eyebrow'>GENERATIVE ADVERSARIAL NETWORK \u00b7 PIX2PIX</div>
    <div class='hero-title'>RangPrakruti</div>
    <div class='hero-sub'>
        Draw a rough doodle on the left. A conditional GAN (or its classical
        stand-in) renders it into a colourised image on the right \u2014
        updating as you draw.
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

with st.expander("How does this actually work? (the GAN concept, briefly)"):
    st.markdown(
        """
A **Pix2Pix** model is a *conditional* GAN: instead of generating images
from random noise, the **Generator** is conditioned on your sketch and
learns to translate it into a realistic image. A **Discriminator** is
trained alongside it to tell real photos apart from the Generator's
output \u2014 looking at overlapping patches rather than the whole image at
once (a "PatchGAN"). The two networks compete: the Generator tries to
fool the Discriminator, and the Discriminator tries not to be fooled.
Over many training steps on paired sketch/photo data, the Generator gets
good enough to turn an unseen sketch into a convincing image.

This project ships the full architecture (`model.py`) and training loop
(`train.py`) so you can train it on your own paired dataset. Until then,
the **Quick Demo** mode uses a classical OpenCV pipeline (region-fill +
edge-preserving smoothing) so the app is fully usable out of the box.
        """
    )

st.markdown("<br>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Studio layout: sketch canvas | transform rail | result
# ---------------------------------------------------------------------------
if "sample_image" not in st.session_state:
    st.session_state.sample_image = None
if "last_hash" not in st.session_state:
    st.session_state.last_hash = None
if "result_image" not in st.session_state:
    st.session_state.result_image = None
if "canvas_key_version" not in st.session_state:
    st.session_state.canvas_key_version = 0

if load_sample:
    st.session_state.sample_image = make_sample_sketch(canvas_size)
    st.session_state.canvas_key_version += 1
if clear_canvas:
    st.session_state.sample_image = None
    st.session_state.result_image = None
    st.session_state.last_hash = None
    st.session_state.canvas_key_version += 1

col_sketch, col_rail, col_result = st.columns([1, 0.12, 1])

with col_sketch:
    st.markdown(
        "<div class='panel'><span class='panel-label'>01 \u00b7 Sketch Pad</span>",
        unsafe_allow_html=True,
    )
    if st_canvas is None:
        st.error("`streamlit-drawable-canvas` is not installed. Run: pip install streamlit-drawable-canvas")
        canvas_result = None
    else:
        canvas_result = st_canvas(
            fill_color="rgba(0, 0, 0, 0)",
            stroke_width=stroke_width,
            stroke_color=stroke_color,
            background_color="#FFFFFF",
            background_image=st.session_state.sample_image,
            update_streamlit=auto_generate,
            height=canvas_size,
            width=canvas_size,
            drawing_mode="freedraw",
            key=f"canvas_{canvas_size}_{st.session_state.canvas_key_version}",
        )
    st.markdown("</div>", unsafe_allow_html=True)

with col_rail:
    st.markdown(
        """
        <div class='transform-rail'>
            <div class='bar'></div>
            <div class='badge'>\u2192</div>
            <div class='bar'></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_result:
    st.markdown(
        "<div class='panel'><span class='panel-label'>02 \u00b7 AI Canvas</span>",
        unsafe_allow_html=True,
    )

    sketch_pil = None
    if canvas_result is not None and canvas_result.image_data is not None:
        if not is_canvas_blank(canvas_result.image_data):
            sketch_pil = canvas_data_to_pil(canvas_result.image_data)
            current_hash = image_hash(canvas_result.image_data)
        else:
            current_hash = None
    else:
        current_hash = None

    manual_trigger = False
    if not auto_generate:
        manual_trigger = st.button("\u2728 Generate", type="primary", use_container_width=True)

    should_render = sketch_pil is not None and (
        (auto_generate and current_hash != st.session_state.last_hash) or manual_trigger
    )

    if should_render:
        with st.spinner("Transforming sketch\u2026"):
            if use_gan:
                net = get_generator()
                st.session_state.result_image = run_generator(net, sketch_pil, size=256)
            else:
                st.session_state.result_image = quick_demo_render(sketch_pil, size=256, seed=42)
        st.session_state.last_hash = current_hash

    if st.session_state.result_image is not None:
        st.image(st.session_state.result_image, use_container_width=True)

        import io
        buf = io.BytesIO()
        st.session_state.result_image.save(buf, format="PNG")
        st.download_button(
            "Download artwork",
            data=buf.getvalue(),
            file_name="sketch_to_art.png",
            mime="image/png",
            use_container_width=True,
        )
    else:
        st.markdown(
            "<div style='padding:3rem 1rem;text-align:center;color:var(--muted);'>"
            "Start sketching to see the magic \u2728</div>",
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    "<div style='text-align:center;color:var(--muted);font-size:0.8rem;margin-top:1.5rem;'>"
    "Built with Streamlit \u00b7 PyTorch \u00b7 OpenCV \u2014 Pix2Pix Conditional GAN</div>",
    unsafe_allow_html=True,
)
