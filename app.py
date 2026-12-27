import streamlit as st
import polygist.validation as validation,polygist.summary as summary,polygist.transcribe as transcribe
import polygist.extraction as extraction,polygist.qa as qa
import uuid,requests,tempfile
from urllib.parse import urlparse
import os,yt_dlp
from langsmith import traceable,trace
from dotenv import load_dotenv


load_dotenv()
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY") or st.secrets["LANGSMITH_API_KEY"]
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "Polygist"
os.environ["LANGSMITH_ENDPOINT"] = "https://eu.api.smith.langchain.com"


if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(uuid.uuid4())

@traceable
def extract_data(file,doc_id):
    if file.type == "application/pdf":
        return extraction.pdf_extraction(file)
    if file.type.startswith("image/"):
        image_format = file.type.split("/")[-1].replace("jpg", "jpeg")
        text = extraction.image_extraction(file.getvalue(), image_format)
        if text.startswith("The Error:"):
            raise RuntimeError(text)
        return text
    ext = "mp4" if file.type == "video/mp4" else "mp3"
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
        tmp.write(file.getvalue())
        path = tmp.name
    try:
        duration = validation.get_duration(path)
        if duration > 1800:
            raise ValueError("Audio/video must be 30 minutes or less.")
        result = summary.audio_video_transcript(path, ext, duration, doc_id)
        if isinstance(result, str):
            raise RuntimeError(result)
        _,segments=result
        speech = "\n".join(f"[{s['start_time']}s] {s['transcript']}" for s in segments)
        if ext == "mp3":
            return speech
        visual = transcribe.visual_summary(path)
        if visual.startswith("The Error:"):
            raise RuntimeError(visual)
        return f"Transcript:\n{speech}\n\nVisuals:\n{visual}"
    finally:
        os.remove(path)


st.info(
    "  POLYGIST \n\n"
    "📄 Summary tab: PDF, image, audio, or video.\n\n "
    "🎙️ Audio/video limited to 30 minutes — longer files will be rejected.\n\n "
    " Copy and paste a URL to get the summary (YouTube links only works locally  )\n\n"
    "❓ Q&A tab: PDF, image, audio or video. Questions are answered from the last file you uploaded.\n\n"
    "Chat and summary results are not saved between refreshes."
)

tab1, tab2 = st.tabs(["Summary", "Q&A"])


with tab1:
    prompt = st.chat_input("Ask for the Summary", accept_file=True, file_type=["pdf", "jpeg", "png", "jpg", "mp3", "mp4","mpeg"])
    if prompt:
        with trace("summary_request", inputs={"text": prompt.text,
                   "files": [f.name for f in prompt.files]})as run:
            if prompt and prompt.files:
                st.session_state.pop("summary_result", None)
                file = prompt.files[0]
                if file.type == "application/pdf":
                    with st.spinner("Processing..."):
                        st.session_state["summary_result"] = summary.pdf_summary(file)

                elif file.type in ("image/jpeg", "image/png", "image/jpg"):
                    with st.spinner("Processing..."):
                        image_bytes = file.getvalue()
                        image_format = file.type.split("/")[-1].replace("jpg", "jpeg")
                        st.session_state["summary_result"] = summary.image_summary(image_bytes, image_format)

                elif file.type in ("audio/mp3", "audio/mpeg", "video/mp4"):
                    ext = "mp4" if file.type == "video/mp4" else "mp3"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
                        tmp.write(file.getvalue())
                        path = tmp.name
                    try:
                        duration = validation.get_duration(path)
                        if duration > 1800:
                            st.error("Audio/video must be 30 minutes or less.")
                        else:
                            with st.spinner("Processing..."):
                                result = summary.audio_video_transcript(path, ext, duration, st.session_state.session_id)
                                if isinstance(result, str):
                                    st.error(result)
                                else:
                                    transcript,segments=result
                                    if ext == "mp3":
                                        st.session_state["summary_result"] = summary.audio_summary(transcript)
                                    else:
                                        visual=transcribe.visual_summary(path)
                                        st.session_state["summary_result"] = summary.video_summary(visual, transcript, segments)
                    finally:
                        if path and os.path.exists(path):
                            os.remove(path)

                else:
                    st.write("Unsupported file type")

            elif prompt and prompt.text and not prompt.files:
                st.session_state.pop("summary_result", None)
                text = prompt.text
                if text.startswith("http"):
                    url = text
                    netloc = urlparse(url).netloc

                if "youtube.com" in netloc or "youtu.be" in netloc:
                    tmp_path = None
                    try:
                        ydl_opts = {
                            'format': 'bv*[ext=mp4][height<=480]+ba[ext=m4a]/b[ext=mp4]',
                            'merge_output_format': 'mp4',
                            'outtmpl': os.path.join(tempfile.gettempdir(), f"{st.session_state.session_id}.%(ext)s"),
                        }
                        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                            info = ydl.extract_info(url, download=True)
                            tmp_path = ydl.prepare_filename(info)
                            duration = info.get("duration")
                            ext = info.get("ext")

                        with st.spinner("Processing..."):
                            result = summary.audio_video_transcript(tmp_path, ext, duration, st.session_state.session_id)
                            if isinstance(result, str):
                                st.error(result)
                            else:
                                transcript,segments=result
                                visual=transcribe.visual_summary(tmp_path)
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
                            st.session_state["summary_result"] = summary.image_summary(data, ext.replace("jpg", "jpeg"))

                    elif ext in ("pdf", "mp3", "mp4"):
                        tmp_path = None
                        try:
                            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
                                tmp.write(data)
                                tmp_path = tmp.name
                            with st.spinner("Processing..."):
                                if ext == "pdf":
                                    st.session_state["summary_result"] = summary.pdf_summary(tmp_path)
                                else:
                                    duration = validation.get_duration(tmp_path)
                                    result = summary.audio_video_transcript(tmp_path, ext, duration, st.session_state.session_id)
                                    if isinstance(result, str):
                                        st.error(result)
                                    elif ext == "mp3":
                                        st.session_state["summary_result"] = summary.audio_summary(result[0])
                                    else:
                                        transcript,segments=result
                                        visual=transcribe.visual_summary(tmp_path)
                                        st.session_state["summary_result"] = summary.video_summary(visual,transcript,segments)
                        finally:
                            if tmp_path and os.path.exists(tmp_path):
                                os.remove(tmp_path)

                    else:
                        st.write("Unsupported URL content type")

            if st.session_state.get("summary_result"):
                st.write(st.session_state["summary_result"])
                run.end(outputs={"summary": st.session_state["summary_result"]})


with tab2:
    prompt = st.chat_input("Attach a file and/or ask a question", accept_file=True,
                           file_type=["pdf", "jpeg", "png", "jpg", "mp3", "mp4", "mpeg"])

    if prompt:
        with trace("qa_request", inputs={"question": prompt.text,
                   "files": [f.name for f in prompt.files]})as run:
            file=prompt.files[0] if prompt.files else None

            if file and file.file_id != st.session_state.get("qa_file_id"):
                st.session_state.pop("qa_doc_id", None)
                st.session_state.pop("qa_file_id", None)
                doc_id = str(uuid.uuid4())
                try:
                    with st.spinner("Processing..."):
                        qa.indexing_data(extract_data(file, doc_id), doc_id)
                    st.session_state["qa_doc_id"] = doc_id
                    st.session_state["qa_file_id"] = file.file_id
                except Exception as e:
                    st.error(f"Error processing file: {e}")

            doc_id = st.session_state.get("qa_doc_id")
            if doc_id and prompt.text:
                with st.spinner("Thinking..."):
                    answer=qa.result_qa(prompt.text,doc_id)
                    st.write(answer)
                    run.end(outputs={"answer": answer})
            elif doc_id:
                st.info("Ask a question about the file")
                run.end(outputs={"answer": "Please attach a file to begin."})
            elif not file:
                st.info("Attach a file first to start asking questions")
                run.end(outputs={"answer": "Please attach a file to begin."})
