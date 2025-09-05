import streamlit as st
#from src.chat_graph import HumanMessage,graph, memory
#from src.transcript_utils import extract_video_id,youTubeTranscript,clean_data,text_splitter
#from src.vector_store import build_vector_store
from dotenv import load_dotenv
import os

load_dotenv()

# Get API key - use Streamlit secrets if available, else fall back to .env
OPENAI_API_KEY = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY"))

if not OPENAI_API_KEY:
    st.error("❌ No OpenAI API Key found. Please set it in .env (local) or Streamlit Secrets (cloud).")
else:
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
from src.chat_graph import HumanMessage,graph, memory
from src.transcript_utils import extract_video_id,youTubeTranscript,clean_data,text_splitter
from src.vector_store import build_vector_store
st.set_page_config(page_title="🎬 Youtube Video chat",layout="centered")
st.title("🎬 YouTube Video Chatbot with LangGraph + Chroma")
video_url= st.text_input("Enter YouTube Video URL:", value="Please enter the video URL")
video_id= extract_video_id(video_url) if video_url else None
if video_id:
    st.video(f"https://www.youtube.com/watch?v={video_id}")
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "vector_store" not in st.session_state:
    st.session_state["vector_store"] = None
if "current_video_id" not in st.session_state:
    st.session_state["current_video_id"] = None

if st.button ("Load Transcript") and st.session_state["current_video_id"] != video_id:
    #if st.session_state["current_video_id"] != video_id:
    st.session_state["messages"] = []           # Clear old chat
    st.session_state["vector_store"] = None     # Clear old vector store
    st.session_state["current_video_id"] = video_id
    with st.spinner("Please wait fetching transcript..."):
        #st.session_state["messages"] = []
        #st.session_state["vector_store"] = None
        transcripts= clean_data(youTubeTranscript(video_id))
        chunks= text_splitter(transcripts)
        st.session_state["vector_store"]=build_vector_store(chunks,video_id)
        st.success("Transcript loaded successfully")

if "vector_store" in st.session_state:
    user_input = st.chat_input("Ask a question about the video...")

    if user_input:
        if user_input.lower() in ["exit", "quit", "bye"]:
            st.chat_message("assistant").markdown("Goodbye! 👋 Thanks for chatting.")
        else:
            st.session_state["messages"].append(HumanMessage(content=user_input))
            thread_id = f"user_{video_id}"

            state = {"messages": st.session_state["messages"], "context_chunks": []}
            
            result= graph.invoke(state, config={"configurable": {"thread_id": thread_id}})

            #llm_streaming = ChatOpenAI(streaming=True, callbacks=[callback])
            #result = graph.invoke(state, config={"configurable": {"thread_id": "user1"}, "llm": llm_streaming})
            
            #ai_msgs = [msg for msg in result["messages"] if not isinstance(msg, HumanMessage)]
            #st.session_state["messages"].extend(ai_msgs)
            st.session_state["messages"] = result["messages"]

    for msg in st.session_state["messages"]:
        if isinstance(msg,HumanMessage):
            with st.chat_message("user"):
                st.markdown(msg.content)   
  
        else:
            with st.chat_message("assistant"):
                st.markdown(msg.content)
