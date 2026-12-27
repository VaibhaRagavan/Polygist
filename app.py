import streamlit as st
import validation,summary,transcribe 
import uuid,requests,tempfile
from urllib.parse import urlparse
import os,yt_dlp
from langsmith import traceable
from dotenv import load_dotenv


load_dotenv()
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY") or st.secrets["LANGSMITH_API_KEY"]
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "Polygist"
os.environ["LANGSMITH_ENDPOINT"] = "https://eu.api.smith.langchain.com"


if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(uuid.uuid4())

st.info(
    "  POLYGIST \n\n"
    "📄 Summary tab: PDF, image, audio, or video.\n\n "
    "🎙️ Audio/video limited to 30 minutes — longer files will be rejected.\n\n "
    " Copy and paste a URL to get the summary (YouTube links only works locally  )\n\n"
    "❓ Q&A tab: PDF only, one PDF per session — refresh the page to start a new PDF or session.\n\n"
    "Chat and summary results are not saved between refreshes."
)

tab1, tab2 = st.tabs(["Summary", "Q&A"])


with tab1:
    prompt = st.chat_input("Ask for the Summary", accept_file=True, file_type=["pdf", "jpeg", "png", "jpg", "mp3", "mp4","mpeg"])

    if prompt and prompt.files:
        file = prompt.files[0]
        if file.type == "application/pdf":
            with st.spinner("Processing..."):
                st.session_state["summary_result"] = summary.pdf_summary(file)

        elif file.type in ("image/jpeg", "image/png", "image/jpg"):
            with st.spinner("Processing..."):
                image_bytes = file.read()
                image_format = file.type.split("/")[-1]
                st.session_state["summary_result"] = summary.image_summary(image_bytes, image_format)

        elif file.type in ("audio/mp3", "audio/mpeg"):
            tmp_path = None
            try:
                ext = file.type.split("/")[-1]
                if ext == "mpeg":
                    ext = "mp3"
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
                    tmp.write(file.read())
                    tmp_path = tmp.name
                duration = validation.get_duration(tmp_path)
                with st.spinner("Processing..."):
                    transcript,_=summary.audio_video_transcript(tmp_path, ext, duration, st.session_state.session_id)
                    st.session_state["summary_result"] = summary.audio_summary(transcript)
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)
        elif file.type=="video/mp4":
            tmp_path = None
            try:
                ext = file.type.split("/")[-1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
                    tmp.write(file.read())
                    tmp_path = tmp.name
                duration = validation.get_duration(tmp_path)
                with st.spinner("Processing..."):
                    transcript,segments=summary.audio_video_transcript(tmp_path, ext, duration, st.session_state.session_id)
                    visual=transcribe.visual_summary(tmp_path)
                    st.session_state["summary_result"] = summary.video_summary(visual, transcript, segments)
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)

        else:
            st.write("Unsupported file type")

    elif prompt and prompt.text and not prompt.files:
        text = prompt.text
        if text.startswith("http"):
            url = text
            netloc = urlparse(url).netloc

            if "youtube.com" in netloc or "youtu.be" in netloc:
                tmp_path = None
                try:
                    ydl_opts = {
                        'format': 'bestaudio/best',
                        'outtmpl': os.path.join(tempfile.gettempdir(), f"{st.session_state.session_id}.%(ext)s"),
                    }
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        info = ydl.extract_info(url, download=True)
                        tmp_path = ydl.prepare_filename(info)
                        duration = info.get("duration")
                        ext = info.get("ext")

                    with st.spinner("Processing..."):
                        transcript,segments=summary.audio_video_transcript(tmp_path, ext, duration, st.session_state.session_id)
                        visual=summary.visual_summary(tmp_path)
                        st.session_state["summary_result"] = summary.video_summary(visual, transcript, segments)

                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        os.remove(tmp_path)

            else:
                response = requests.get(url)
                data = response.content
                content_type = response.headers.get("Content-Type", "")
                ext = content_type.split(";")[0].split("/")[-1]
                if ext == "mpeg":
                    ext = "mp3"

                if ext in ("jpeg", "png", "jpg"):
                    with st.spinner("Processing..."):
                        st.session_state["summary_result"] = summary.image_summary(data, ext)

                elif ext in ("pdf", "mp3", "mp4"):
                    tmp_path = None
                    try:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
                            tmp.write(data)
                            tmp_path = tmp.name
                        with st.spinner("Processing..."):
                            if ext == "pdf":
                                st.session_state["summary_result"] = summary.pdf_summary(tmp_path)
                            if ext =="mp3":
                                duration = validation.get_duration(tmp_path)
                                transcript,_=summary.audio_video_transcript(tmp_path, ext, duration, st.session_state.session_id)
                                st.session_state["summary_result"] = summary.audio_summary(transcript)
                            else:
                                duration = validation.get_duration(tmp_path)
                                transcript,segments=summary.audio_video_transcript(tmp_path, ext, duration, st.session_state.session_id)
                                visual=summary.visual_summary(tmp_path)
                                st.session_state["summary_result"] = summary.video_summary(visual,transcript,segments)
                    finally:
                        if tmp_path and os.path.exists(tmp_path):
                            os.remove(tmp_path)

                else:
                    st.write("Unsupported URL content type")

    if st.session_state.get("summary_result"):
        st.write(st.session_state["summary_result"])


with tab2:
    prompt = st.chat_input("Enter your question and upload your file ", accept_file=True, file_type=["pdf", "jpeg", "png", "jpg", "mp3", "mp4","mpeg"])
    if prompt:
        query = prompt.text
        files = prompt.files
        file = files[0] if files else None
        file_type= file.type.split("/")[-1] 
        if (file and not st.session_state.get("qa_processed")) or (query and st.session_state.get("qa_processed")):
            with st.spinner("Processing..."):
                result = summary.result_qa(query, file, st.session_state.session_id,file_type)
            if result:
                st.write(result)
            elif not query:
                st.write("Source uploaded.please type your question")
        elif query and not st.session_state.get("qa_processed"):
            st.write("Please attach a Source file along with your question first")