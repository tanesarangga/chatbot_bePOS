# Import the necessary libraries
import streamlit as st  # For creating the web app interface
from langchain_google_genai import ChatGoogleGenerativeAI  # For interacting with Google Gemini via LangChain
from langgraph.prebuilt import create_react_agent  # For creating a ReAct agent
from langchain_core.messages import HumanMessage, AIMessage  # For message formatting
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.tools.retriever import create_retriever_tool
import asyncio

# --- Custom Theme and CSS ---
st.set_page_config(
    page_title="HelpBot IT Support",
    page_icon="🛠️",
    layout="centered"
)
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap');
    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
        background-color: #F5F7FA;
    }
    .stApp {
        background-color: #F5F7FA;
    }
    .stChatMessage {
        border-radius: 8px;
        margin-bottom: 8px;
    }
    .stChatMessage.user {
        background-color: #E3F2FD;
        color: #1E88E5;
    }
    .stChatMessage.assistant {
        background-color: #E8F5E9;
        color: #43A047;
    }
    </style>
""", unsafe_allow_html=True)

# --- Homepage Welcome & Description ---
st.title("🛠️ HelpBot IT Support")
st.caption("A fast, friendly chatbot for troubleshooting IT issues and learning bePOS. For retail store and HQ staff.")
st.markdown("""
> **Welcome to HelpBot!**
>
> - Ask about troubleshooting computers, printers, or internet issues.
> - Get step-by-step help using the bePOS POS system.
>
> _Type your question below to get started._
""")

# --- 2. Sidebar for Settings ---

# Create a sidebar section for app settings using 'with st.sidebar:'
with st.sidebar:
    # Add a subheader to organize the settings
    st.subheader("Settings")
    
    # Create a button to reset the conversation.
    # 'help' provides a tooltip that appears when hovering over the button.
    reset_button = st.button("Reset Conversation", help="Clear all messages and start fresh")
    st.markdown("---")
    st.subheader("Admin: Manualbook Loader (Embedded)")
    st.info("Manualbook.pdf is loaded and indexed for chatbot reference.", icon="📄")

# --- 3. API Key and Agent Initialization ---

# Ensure an event loop exists for async gRPC
try:
    asyncio.get_event_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

# Embed your Gemini API key here
GOOGLE_API_KEY = "AIzaSyBB3EKzehW7HOXbFUqycAZaljJ0Wmch_sc"  # <-- Replace with your actual key

# Load and embed manualbook.pdf
def load_manualbook():
    loader = PyPDFLoader("D:\_ProjectPep\chatbot_bePOS_v2\ManualBook_bePOS.pdf")
    docs = loader.load()
    embeddings = GoogleGenerativeAIEmbeddings(
        google_api_key=GOOGLE_API_KEY,
        model="models/embedding-001"
    )
    vectorstore = FAISS.from_documents(docs, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    tool = create_retriever_tool(
        retriever,
        name="manualbook_search",
        description="Search the bePOS manualbook for instructions and troubleshooting."
    )
    return tool

manualbook_tool = load_manualbook()

# Agent initialization (no API key input needed)
if "agent" not in st.session_state:
    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=GOOGLE_API_KEY,
            temperature=0.7
        )
        st.session_state.agent = create_react_agent(
            model=llm,
            tools=[manualbook_tool],
            prompt=(
                "You are HelpBot, an IT support chatbot for retail store and HQ staff. "
                "Assist users with troubleshooting computers, printers, internet, and provide step-by-step help for using the bePOS POS system. "
                "Use internal manualbook data if available. Respond in a supportive, concise, and clear manner."
            )
        )
    except Exception as e:
        st.error(f"Agent initialization error: {e}")
        st.stop()

# --- 4. Chat History Management ---

# Initialize the message history (as a list) if it doesn't exist.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Handle the reset button click.
if reset_button:
    # If the reset button is clicked, clear the agent and message history from memory.
    st.session_state.pop("agent", None)
    st.session_state.pop("messages", None)
    # st.rerun() tells Streamlit to refresh the page from the top.
    st.rerun()

# --- 5. Display Past Messages ---

# Loop through every message currently stored in the session state.
for msg in st.session_state.messages:
    # For each message, create a chat message bubble with the appropriate role ("user" or "assistant").
    with st.chat_message(msg["role"]):
        # Display the content of the message using Markdown for nice formatting.
        st.markdown(msg["content"])
        # Show feedback only for assistant messages
        if msg["role"] == "assistant":
            if "feedback" not in msg:
                st.write("**Was this answer helpful?**")
                col1, col2 = st.columns([1, 1])
                with col1:
                    if st.button("👍", key=f"up_{len(st.session_state.messages)}"):
                        msg["feedback"] = "up"
                with col2:
                    if st.button("👎", key=f"down_{len(st.session_state.messages)}"):
                        msg["feedback"] = "down"
                feedback_text = st.text_input("Optional feedback:", key=f"fb_{len(st.session_state.messages)}")
                if feedback_text:
                    msg["feedback_text"] = feedback_text
            else:
                st.write(f"Feedback: {'👍' if msg['feedback']=='up' else '👎'}")
                if "feedback_text" in msg:
                    st.write(f"Comment: {msg['feedback_text']}")

# --- 6. Handle User Input and Agent Communication ---

# Create a chat input box at the bottom of the page.
# The user's typed message will be stored in the 'prompt' variable.
prompt = st.chat_input("Masukan pertanyaan tentang Kendala komputer dan aplikasi bePOS disini...")

# Check if the user has entered a message.
if prompt:
    # 1. Add the user's message to our message history list.
    st.session_state.messages.append({"role": "user", "content": prompt})
    # 2. Display the user's message on the screen immediately for a responsive feel.
    with st.chat_message("user"):
        st.markdown(prompt)

    # 3. Get the assistant's response.
    # Use a 'try...except' block to gracefully handle potential errors (e.g., network issues, API errors).
    try:
        # Convert the message history to the format expected by the agent
        messages = []
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=msg["content"]))
        
        # Send the user's prompt to the agent
        response = st.session_state.agent.invoke({"messages": messages})
        
        # Extract the answer from the response
        if "messages" in response and len(response["messages"]) > 0:
            answer = response["messages"][-1].content
        else:
            answer = "I'm sorry, I couldn't generate a response."
    except Exception as e:
        # If any error occurs, create an error message to display to the user.
        answer = f"An error occurred: {e}"

    # 4. Display the assistant's response.
    with st.chat_message("assistant"):
        st.markdown(answer)
        # Feedback UI for new assistant message
        st.write("**Was this answer helpful?**")
        col1, col2 = st.columns([1, 1])
        feedback = None
        with col1:
            if st.button("👍", key=f"up_new_{len(st.session_state.messages)}"):
                feedback = "up"
        with col2:
            if st.button("👎", key=f"down_new_{len(st.session_state.messages)}"):
                feedback = "down"
        feedback_text = st.text_input("Optional feedback:", key=f"fb_new_{len(st.session_state.messages)}")
    # 5. Add the assistant's response to the message history list.
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "feedback": feedback,
        "feedback_text": feedback_text if feedback_text else None
    })