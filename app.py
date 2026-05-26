import os
import streamlit as st
from graph import app_graph
from ingest import ingest_documents, DATA_DIR

st.set_page_config(page_title="Agentic RAG")
st.title("Agentic RAG")
st.markdown("Agentic RAG system built with LangGraph, ChromaDB and Groq")

# Initialise chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar for file upload and ingestion
with st.sidebar:
    with st.expander("Knowledge Base Management", expanded=False):
        uploaded_files = st.file_uploader(
            "Upload documents", 
            type=["pdf", "txt"], 
            accept_multiple_files=True
        )
        
        if st.button("Process Documents"):
            if uploaded_files:
                # Create data dir if not exists
                if not os.path.exists(DATA_DIR):
                    os.makedirs(DATA_DIR)
                
                # Save uploaded files
                for file in uploaded_files:
                    file_path = os.path.join(DATA_DIR, file.name)
                    with open(file_path, "wb") as f:
                        f.write(file.getbuffer())
                
                st.success(f"Saved {len(uploaded_files)} files to {DATA_DIR}.")
                
                with st.spinner("Ingesting into ChromaDB..."):
                    try:
                        ingest_documents()
                        st.success("Ingestion completed")
                    except Exception as e:
                        st.error(f"Error during ingestion: {e}")
            else:
                st.warning("Please upload files first.")


# Display chat messages from history on app rerun
if not st.session_state.messages:
    st.info("**Welcome to Agentic RAG!** I am ready to answer questions...")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("*Try asking:* What is the policy for parental leave?")
    with col2:
        st.markdown("*Try asking:* What was the total revenue in Q3?")

for msg_idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message:
            for src_idx, src in enumerate(message["sources"]):
                with st.popover(f"Citation: {src['name']}"):
                    st.markdown(f"**Excerpt:**\n\n{src['content']}")
                    if src.get("path") and os.path.exists(src["path"]):
                        with open(src["path"], "rb") as f:
                            st.download_button(
                                label=f"Download {os.path.basename(src['path'])}",
                                data=f,
                                file_name=os.path.basename(src["path"]),
                                key=f"dl_{msg_idx}_{src_idx}"
                            )

# React to user input
if prompt := st.chat_input("Ask any question..."):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.status("Analyzing request...", expanded=True) as status:
            try:
                # Prepare initial state
                # Pass all previous messages (excluding the current prompt) as chat history
                inputs = {
                    "question": prompt,
                    "chat_history": st.session_state.messages[:-1]
                }
                
                # We can stream or just invoke. Since we have a complex graph with multiple steps,
                # we can invoke and get the final state.
                final_state = None
                for output in app_graph.stream(inputs):
                    for key, value in output.items():
                        status.update(label=f"Executing step: {key}...", state="running")
                        final_state = value
                
                status.update(label="Analysis complete!", state="complete", expanded=False)
                
                if final_state and "generation" in final_state:
                    response = final_state["generation"]
                    
                    # Extract and append sources
                    sources_data = []
                    if "documents" in final_state and final_state["documents"]:
                        seen_names = set()
                        for doc in final_state["documents"]:
                            if "source" in doc.metadata:
                                src = doc.metadata["source"]
                                
                                if src.startswith("http"):
                                    name = src
                                    path = None
                                else:
                                    basename = os.path.basename(src)
                                    meta_info = []
                                    if "page" in doc.metadata:
                                        meta_info.append(f"Page {doc.metadata['page']}")
                                    if meta_info:
                                        basename += f" ({', '.join(meta_info)})"
                                    name = basename
                                    path = src
                                
                                unique_key = name + doc.page_content
                                if unique_key not in seen_names:
                                    seen_names.add(unique_key)
                                    sources_data.append({
                                        "name": name,
                                        "content": doc.page_content,
                                        "path": path
                                    })
                        
                        if sources_data:
                            response += "\n\n**Sources:**"
                            for i, src in enumerate(sources_data, 1):
                                response += f"\n{i}. {src['name']}"

                    st.markdown(response)
                    
                    if sources_data:
                        msg_idx = len(st.session_state.messages)
                        for src_idx, src in enumerate(sources_data):
                            with st.popover(f"📄 Citation: {src['name']}"):
                                st.markdown(f"**Excerpt:**\n\n{src['content']}")
                                if src.get("path") and os.path.exists(src["path"]):
                                    with open(src["path"], "rb") as f:
                                        st.download_button(
                                            label=f"Download {os.path.basename(src['path'])}",
                                            data=f,
                                            file_name=os.path.basename(src["path"]),
                                            key=f"dl_new_{msg_idx}_{src_idx}"
                                        )

                    # add ahent response to chat history
                    st.session_state.messages.append({"role": "assistant", "content": response, "sources": sources_data})
                else:
                    st.error("Failed to generate an answer.")
            except Exception as e:
                status.update(label="Error occurred", state="error", expanded=False)
                st.error(f"An error occurred: {e}")
