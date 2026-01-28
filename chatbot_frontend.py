import streamlit as st
import uuid
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from chatbot_backend import chatbot, retrieve_all_threads

# ================= Page Config =================
st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="wide"
)

# ================= Utilities =================
def generate_thread_id():
    return str(uuid.uuid4())

def reset_chat():
    new_id = generate_thread_id()
    st.session_state.thread_id = new_id
    st.session_state.message_history = []
    add_thread(new_id)

def add_thread(thread_id):
    if thread_id not in st.session_state.chat_threads:
        st.session_state.chat_threads.append(thread_id)

def load_conversation(thread_id):
    state = chatbot.get_state(
        config={"configurable": {"thread_id": thread_id}}
    )
    return state.values.get("messages", [])

# ================= Session Init =================
if "message_history" not in st.session_state:
    st.session_state.message_history = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state.chat_threads = retrieve_all_threads()

add_thread(st.session_state.thread_id)

# ================= Sidebar =================
with st.sidebar:
    st.title("🤖 AI Chatbot")

    st.button("➕ New Chat", use_container_width=True, on_click=reset_chat)

    st.divider()
    st.subheader("💬 Conversations")

    for i, tid in enumerate(st.session_state.chat_threads[::-1], 1):
        if st.button(f"Chat {i}", key=tid):
            st.session_state.thread_id = tid
            messages = load_conversation(tid)

            history = []
            for m in messages:
                role = "user" if isinstance(m, HumanMessage) else "assistant"
                history.append({"role": role, "content": m.content})

            st.session_state.message_history = history

# ================= Chat UI =================
st.markdown(
    """
    <style>
    .chat-container {
        max-width: 900px;
        margin: auto;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="chat-container">', unsafe_allow_html=True)

for msg in st.session_state.message_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

st.markdown("</div>", unsafe_allow_html=True)

# ================= Input =================
user_input = st.chat_input("Message AI...")

if user_input:
    # Show user message
    st.session_state.message_history.append(
        {"role": "user", "content": user_input}
    )
    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state.thread_id},
        "metadata": {"thread_id": st.session_state.thread_id},
    }

    with st.chat_message("assistant"):
        status_box = {"box": None}

        def stream_response():
            for chunk, _ in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(chunk, ToolMessage):
                    tool_name = getattr(chunk, "name", "tool")
                    if status_box["box"] is None:
                        status_box["box"] = st.status(
                            f"🔧 Running `{tool_name}`",
                            expanded=True
                        )
                    else:
                        status_box["box"].update(
                            label=f"🔧 Running `{tool_name}`",
                            state="running"
                        )

                if isinstance(chunk, AIMessage):
                    yield chunk.content

        ai_text = st.write_stream(stream_response())

        if status_box["box"]:
            status_box["box"].update(
                label="✅ Tool finished",
                state="complete",
                expanded=False
            )

    st.session_state.message_history.append(
        {"role": "assistant", "content": ai_text}
    )
