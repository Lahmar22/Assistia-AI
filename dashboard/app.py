import json
import os

import requests
import streamlit as st


DEFAULT_API_BASE = "http://localhost:8000/v1"
DEFAULT_MODEL = "assistia"


def completion_url(api_base: str) -> str:
    base = api_base.strip().rstrip("/")
    if not base:
        raise ValueError("The vLLM API URL cannot be empty.")
    if base.endswith("/chat/completions"):
        return base
    if not base.endswith("/v1"):
        base += "/v1"
    return base + "/chat/completions"


def stream_reply(api_base: str, model: str, messages: list[dict]):
    """Yield generated text chunks from the vLLM streaming endpoint."""
    response = requests.post(
        completion_url(api_base),
        json={
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": 0.3,
            "max_tokens": 512,
        },
        stream=True,
        timeout=(10, 300),
    )
    try:
        if not response.ok:
            detail = response.text[:1000]
            raise requests.HTTPError(
                f"API vLLM ({response.status_code}): {detail}",
                response=response,
            )

        for line in response.iter_lines():
            if isinstance(line, bytes):
                line = line.decode("utf-8")
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = event.get("choices") or []
            if choices:
                content = (choices[0].get("delta") or {}).get("content")
                if content:
                    yield content
    finally:
        response.close()


def main() -> None:
    st.set_page_config(
        page_title="Assistia AI",
        page_icon="✨",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        """
        <style>
        :root {
            --ink: #17243b;
            --muted: #71809a;
            --accent: #4968e8;
            --accent-light: #edf0ff;
        }
        .stApp {
            background:
                radial-gradient(ellipse at 10% 0%, rgba(198, 219, 255, .42), transparent 34rem),
                #f7f8fc;
            color: var(--ink);
            font-family: Inter, ui-sans-serif, system-ui, sans-serif;
        }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stMain"] .block-container {
            max-width: 850px;
            padding: 2.4rem 1.4rem 7rem;
        }
        h1, h2, h3 { font-family: Inter, ui-sans-serif, system-ui, sans-serif; color: var(--ink); }
        .topline {
            display: flex;
            align-items: center;
            gap: .75rem;
            margin-bottom: 2.8rem;
        }
        .brand-mark {
            display: grid;
            place-items: center;
            width: 42px;
            height: 42px;
            border-radius: 14px;
            color: white;
            font-size: 21px;
            font-weight: 800;
            background: linear-gradient(145deg, #7185ff, #435bd5);
            box-shadow: 0 8px 18px rgba(73, 104, 232, .24);
        }
        .brand-name { font: 800 1.12rem Inter, ui-sans-serif, system-ui, sans-serif; letter-spacing: -.04em; }
        .brand-name span { color: var(--accent); }
        .eyebrow {
            color: var(--accent);
            font-size: .72rem;
            font-weight: 700;
            letter-spacing: .13em;
            text-transform: uppercase;
            margin-bottom: .65rem;
        }
        .intro-title {
            font: 800 clamp(2rem, 5vw, 3.15rem)/1.12 Inter, ui-sans-serif, system-ui, sans-serif;
            letter-spacing: -.055em;
            margin: 0 0 .8rem;
            color: var(--ink);
        }
        .intro-title span {
            background: linear-gradient(90deg, #4968e8, #8b62db);
            background-clip: text;
            -webkit-background-clip: text;
            color: transparent;
        }
        .intro-copy {
            max-width: 570px;
            color: var(--muted);
            font-size: 1.02rem;
            line-height: 1.7;
            margin: 0;
        }
        .welcome-card {
            margin: 2rem 0 1.2rem;
            padding: 1.45rem 1.55rem;
            border: 1px solid rgba(220, 226, 239, .9);
            border-radius: 20px;
            background: rgba(255, 255, 255, .78);
            box-shadow: 0 12px 32px rgba(27, 45, 85, .045);
        }
        .welcome-card strong {
            display: block;
            margin-bottom: .35rem;
            font: 700 1.08rem Inter, ui-sans-serif, system-ui, sans-serif;
            color: var(--ink);
        }
        .welcome-card p { color: var(--muted); margin: 0; line-height: 1.55; }
        .suggestion-label {
            color: #8a96aa;
            font-size: .74rem;
            font-weight: 700;
            letter-spacing: .1em;
            text-transform: uppercase;
            margin: 1.5rem 0 .7rem;
        }
        div.stButton > button {
            min-height: 3.15rem;
            border: 1px solid #e3e8f2;
            border-radius: 14px;
            background: rgba(255, 255, 255, .8);
            color: #34425c;
            font-weight: 600;
            text-align: left;
            transition: border-color .18s ease, box-shadow .18s ease, transform .18s ease;
        }
        div.stButton > button:hover {
            border-color: #b7c3ff;
            color: var(--accent);
            box-shadow: 0 7px 18px rgba(73, 104, 232, .09);
            transform: translateY(-1px);
        }
        [data-testid="stChatMessage"] {
            padding: .8rem 1rem;
            margin-bottom: .9rem;
            border: 1px solid #e8ebf3;
            border-radius: 18px;
            background: rgba(255, 255, 255, .82);
            box-shadow: 0 5px 16px rgba(27, 45, 85, .035);
        }
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
            line-height: 1.7;
        }
        [data-testid="stChatInput"] {
            border: 1px solid #dfe5f0;
            border-radius: 20px;
            background: #fff;
            box-shadow: 0 10px 35px rgba(27, 45, 85, .09);
        }
        [data-testid="stBottom"] > div {
            background: linear-gradient(to bottom, rgba(247, 248, 252, 0), rgba(247, 248, 252, .96) 24%, #f7f8fc 100%);
            backdrop-filter: blur(12px);
        }
        [data-testid="stChatInput"] > div {
            background: #fff !important;
        }
        [data-testid="stChatInputTextArea"]::placeholder {
            color: #8a96aa !important;
            opacity: 1;
        }
        [data-testid="stChatInput"]:focus-within {
            border-color: #aab8ff;
            box-shadow: 0 0 0 3px rgba(73, 104, 232, .11), 0 10px 35px rgba(27, 45, 85, .08);
        }
        [data-testid="stChatInputSubmitButton"] {
            color: #fff !important;
            background: var(--accent) !important;
            border-radius: 12px;
        }
        .footnote {
            color: #98a2b3;
            font-size: .75rem;
            text-align: center;
            margin-top: .8rem;
        }
        @media (max-width: 640px) {
            [data-testid="stMain"] .block-container { padding: 1.5rem 1rem 6rem; }
            .topline { margin-bottom: 2rem; }
            .intro-copy { font-size: .95rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    api_base = os.getenv("VLLM_API_BASE", DEFAULT_API_BASE)
    model = os.getenv("VLLM_MODEL", DEFAULT_MODEL)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    header, action = st.columns([0.78, 0.22], vertical_alignment="center")
    with header:
        st.markdown(
            '<div class="topline"><div class="brand-mark">A</div>'
            '<div class="brand-name">assistia<span>AI</span></div></div>',
            unsafe_allow_html=True,
        )
    with action:
        if st.button(
            "New chat",
            disabled=not st.session_state.messages,
            use_container_width=True,
        ):
            st.session_state.messages = []
            st.rerun()

    st.markdown(
        '<div class="eyebrow">Your customer support assistant</div>'
        '<h1 class="intro-title">How can I<br><span>help you today?</span></h1>'
        '<p class="intro-copy">Ask about an order, delivery, or refund. '
        'I’m here to help.</p>',
        unsafe_allow_html=True,
    )

    if not st.session_state.messages:
        st.markdown(
            '<div class="welcome-card"><strong>Welcome to Assistia</strong>'
            '<p>Tell us what you need, or choose a suggestion to get started.</p></div>'
            '<div class="suggestion-label">Suggestions to get started</div>',
            unsafe_allow_html=True,
        )
        suggestions = [
            "Track my order",
            "Request a refund",
            "Change my delivery address",
        ]
        suggestion_columns = st.columns(3)
        for column, suggestion in zip(suggestion_columns, suggestions):
            with column:
                if st.button(suggestion, use_container_width=True):
                    st.session_state.suggested_prompt = suggestion
                    st.rerun()

    for message in st.session_state.messages:
        avatar = "🤖" if message["role"] == "assistant" else "🙂"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])

    suggested_prompt = st.session_state.pop("suggested_prompt", None)
    prompt = st.chat_input("Type your message...")
    if suggested_prompt and not prompt:
        prompt = suggested_prompt
    if not prompt:
        st.markdown(
            '<div class="footnote">Assistia can make mistakes. '
            'Please verify important information.</div>',
            unsafe_allow_html=True,
        )
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🙂"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        generated = ""
        try:
            with st.spinner("Assistia is preparing a response..."):
                for chunk in stream_reply(
                    api_base,
                    model,
                    st.session_state.messages,
                ):
                    generated += chunk
                    response_placeholder.markdown(generated + "▌")
            response_placeholder.markdown(generated or "_No response received._")
            st.session_state.messages.append(
                {"role": "assistant", "content": generated}
            )
            st.markdown(
                '<div class="footnote">Assistia can make mistakes. '
                'Please verify important information.</div>',
                unsafe_allow_html=True,
            )
        except (requests.RequestException, ValueError) as exc:
            response_placeholder.empty()
            st.error(
                f"Could not connect to vLLM. Check that the server is running "
                f"and try again. Details: {exc}"
            )


if __name__ == "__main__":
    main()