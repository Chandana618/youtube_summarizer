import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi
from groq import Groq
import re

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="YouTube Summarizer",
    page_icon="🎬",
    layout="centered"
)

# ── Helper: extract video ID ──────────────────────────────────
def extract_video_id(url: str):
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"(?:youtu\.be\/)([0-9A-Za-z_-]{11})",
        r"(?:embed\/)([0-9A-Za-z_-]{11})"
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None

# ── Helper: get transcript ────────────────────────────────────
def get_transcript(video_id: str):
    try:
        ytt_api = YouTubeTranscriptApi()
        fetched = ytt_api.fetch(video_id)
        return " ".join([entry.text for entry in fetched])
    except Exception:
        try:
            ytt_api = YouTubeTranscriptApi()
            transcript_list = ytt_api.list(video_id)
            for transcript in transcript_list:
                fetched = transcript.fetch()
                return " ".join([entry.text for entry in fetched])
        except Exception:
            return None

# ── Helper: summarize with Groq ───────────────────────────────
import concurrent.futures
import time

def summarize_with_groq(transcript: str, model: str, style: str) -> str:
    style_prompts = {
        "Concise (3-5 bullets)": "Summarize this text in 2 bullet points only.",
        "Detailed Paragraph": "Summarize this text in 2 sentences only.",
        "Key Takeaways": "Give 2 key takeaways from this text only.",
        "ELI5 (Simple)": "Explain this text simply in 2 sentences only.",
    }
    final_style_prompts = {
        "Concise (3-5 bullets)": "Combine these notes into 5 final bullet points about the video.",
        "Detailed Paragraph": "Combine these notes into a 2-3 paragraph final summary of the video.",
        "Key Takeaways": "Combine these notes into 5 numbered final key takeaways from the video.",
        "ELI5 (Simple)": "Combine these notes into a simple easy-to-understand summary of the video.",
    }

    client = Groq(api_key=st.secrets["GROQ_API_KEY"])

    # Chunk transcript — 800 words is safe even for 6K TPM models
    words = transcript.split()
    chunk_size = 800
    chunks = [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]

    st.info(f"📦 {len(chunks)} chunks detected — summarizing...")

    # ── Call with auto retry on 429 ──────────────────────────────
    def call_groq(prompt, max_out):
        for attempt in range(5):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_out
                )
                return resp.choices[0].message.content.strip()
            except Exception as e:
                msg = str(e)
                if "429" in msg:
                    # Parse wait time from error, default 15s
                    wait = 15
                    import re
                    match = re.search(r"try again in (\d+\.?\d*)s", msg)
                    if match:
                        wait = float(match.group(1)) + 1
                    st.warning(f"⏳ Rate limit hit — waiting {int(wait)}s before retry...")
                    time.sleep(wait)
                else:
                    raise e
        raise Exception("Max retries exceeded. Please try again in a minute.")

    # ── Summarize each chunk (parallel, 3 workers) ───────────────
    def summarize_chunk(args):
        idx, chunk = args
        prompt = f"{style_prompts[style]}\n\nText:\n{chunk}"
        return idx, call_groq(prompt, max_out=100)

    results = [None] * len(chunks)
    # Use 3 workers for 6K TPM models, 8 for llama-4-scout (30K TPM)
    workers = 8 if "llama-4-scout" in model else 3
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for idx, summary in executor.map(summarize_chunk, enumerate(chunks)):
            results[idx] = summary

    if len(results) == 1:
        return results[0]

    # ── Final combine ────────────────────────────────────────────
    combined = "\n".join([f"- {s}" for s in results])
    final_prompt = f"{final_style_prompts[style]}\n\nNotes:\n{combined}"
    return call_groq(final_prompt, max_out=500)

# ── UI ────────────────────────────────────────────────────────
st.title("🎬 YouTube Video Summarizer")
st.markdown("Paste a YouTube URL and get an AI-powered summary using a **free Groq LLM**.")

st.divider()

# Sidebar settings
with st.sidebar:
    st.header("⚙️ Settings")
    # NEW - replace with this
    model_choice = st.selectbox(
    "Select Groq Model",
    [
        "meta-llama/llama-4-scout-17b-16e-instruct",  # ✅ 30,000 TPM - Best for long videos
        "llama-3.3-70b-versatile",                    # 6,000 TPM - Best quality
        "llama-3.1-8b-instant",                       # 6,000 TPM - Fastest
        "openai/gpt-oss-20b",                         # 6,000 TPM - Ultra fast
    ],
    help="llama-4-scout has 5x higher token limit — recommended for long videos"
)
    summary_style = st.selectbox(
        "Summary Style",
        ["Concise (3-5 bullets)", "Detailed Paragraph", "Key Takeaways", "ELI5 (Simple)"]
    )
    st.markdown("---")
    st.markdown("**Model Guide:**")
    st.markdown("- `llama-3.1-8b-instant` → Fastest, great for quick summaries")
    st.markdown("- `llama-3.3-70b-versatile` → Best quality summaries")
    st.markdown("- `openai/gpt-oss-20b` → Ultra fast, very capable")
    st.markdown("- `openai/gpt-oss-120b` → Most powerful, detailed output")

# Main input
url_input = st.text_input(
    "🔗 YouTube URL",
    placeholder="https://www.youtube.com/watch?v=...",
)

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    generate_btn = st.button("✨ Generate Summary", use_container_width=True, type="primary")

# Processing
if generate_btn:
    if not url_input.strip():
        st.warning("⚠️ Please enter a YouTube URL.")
    else:
        video_id = extract_video_id(url_input)

        if not video_id:
            st.error("❌ Invalid YouTube URL. Please check and try again.")
        else:
            with st.spinner("📄 Fetching video transcript..."):
                transcript = get_transcript(video_id)

            if not transcript:
                st.error("❌ Could not fetch transcript. The video may have captions disabled.")
            else:
                st.success(f"✅ Transcript fetched! ({len(transcript.split())} words)")

                with st.expander("📜 View Raw Transcript"):
                    st.text_area("Transcript", transcript[:3000] + "..." if len(transcript) > 3000 else transcript, height=200)

                with st.spinner(f"🤖 Summarizing with {model_choice}..."):
                    try:
                        summary = summarize_with_groq(transcript, model_choice, summary_style)
                        st.divider()
                        st.subheader("📝 Summary")
                        st.markdown(summary)

                        st.download_button(
                            label="⬇️ Download Summary",
                            data=summary,
                            file_name="video_summary.txt",
                            mime="text/plain"
                        )
                    except Exception as e:
                        st.error(f"❌ Groq error: {str(e)}")

st.divider()
st.caption("Built with Streamlit + Groq | 100% Free")