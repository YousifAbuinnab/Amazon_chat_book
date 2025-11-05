"""Streamlit chatbot application for Amazon Books data."""

import streamlit as st
import pandas as pd
from pathlib import Path
from amazon_books_chatbot.data_loader import BookDataLoader
from amazon_books_chatbot.llm_helper import BookLLMHelper
import os
from dotenv import load_dotenv

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Amazon Books Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "data_loader" not in st.session_state:
    st.session_state.data_loader = None

if "llm_helper" not in st.session_state:
    st.session_state.llm_helper = None

if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False


@st.cache_data
def load_book_data():
    """Load book data with caching."""
    metadata_path = Path("archive/amazon_books_metadata_sample_20k.csv")
    reviews_path = Path("archive/amazon_books_reviews_sample_20k.csv")
    
    loader = BookDataLoader(str(metadata_path), str(reviews_path))
    loader.load_data()
    return loader


def initialize_app():
    """Initialize the application."""
    # Load data
    if st.session_state.data_loader is None:
        with st.spinner("Loading book data... This may take a moment."):
            try:
                st.session_state.data_loader = load_book_data()
                st.session_state.data_loaded = True
                st.success("Data loaded successfully!")
            except Exception as e:
                st.error(f"Error loading data: {str(e)}")
                st.session_state.data_loaded = False
                return
    
    # Initialize LLM helper
    if st.session_state.llm_helper is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            st.error("⚠️ OpenAI API key not found. Please set OPENAI_API_KEY in your .env file.")
            return
        
        try:
            st.session_state.llm_helper = BookLLMHelper(api_key=api_key)
        except Exception as e:
            st.error(f"Error initializing LLM: {str(e)}")
            return


def search_relevant_data(query: str, limit: int = 10) -> str:
    """
    Search for relevant data based on user query.
    
    Args:
        query: User's search query
        limit: Maximum number of results
        
    Returns:
        Formatted context string
    """
    if not st.session_state.data_loaded or st.session_state.data_loader is None:
        return "Data not loaded."
    
    loader = st.session_state.data_loader
    context_parts = []
    query_lower = query.lower()
    
    # Extract keywords (remove common words)
    stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
                  'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'should',
                  'could', 'may', 'might', 'must', 'can', 'about', 'what', 'which',
                  'who', 'where', 'when', 'why', 'how', 'tell', 'me', 'show', 'find',
                  'get', 'give', 'books', 'book', 'author', 'authors'}
    
    keywords = [word for word in query_lower.split() if word not in stop_words and len(word) > 2]
    
    # Search strategy 1: Author-specific queries
    if any(word in query_lower for word in ["author", "by", "written by"]):
        # Try to find author name in query
        author_name = None
        for keyword in keywords:
            matching_authors = loader.metadata_df[
                loader.metadata_df['author_name'].str.contains(keyword, case=False, na=False)
            ]['author_name'].unique()
            
            if len(matching_authors) > 0:
                author_name = matching_authors[0]
                break
        
        if author_name:
            author_books = loader.get_author_info(author_name, limit=limit)
            for _, row in author_books.iterrows():
                context_parts.append(loader.format_book_for_context(row))
        else:
            # Search all authors for keyword matches
            author_books = loader.metadata_df[
                loader.metadata_df['author_name'].str.contains('|'.join(keywords), case=False, na=False, regex=True)
            ].head(limit)
            for _, row in author_books.iterrows():
                context_parts.append(loader.format_book_for_context(row))
    
    # Search strategy 2: Category/topic queries
    elif any(word in query_lower for word in ["category", "genre", "topic", "about"]):
        category_books = loader.metadata_df[
            loader.metadata_df['main_category'].str.contains('|'.join(keywords), case=False, na=False, regex=True) |
            loader.metadata_df['category_level_1_main'].str.contains('|'.join(keywords), case=False, na=False, regex=True) |
            loader.metadata_df['description'].str.contains('|'.join(keywords), case=False, na=False, regex=True)
        ].head(limit)
        for _, row in category_books.iterrows():
            context_parts.append(loader.format_book_for_context(row))
    
    # Search strategy 3: Rating/recommendation queries
    elif any(word in query_lower for word in ["best", "top", "rated", "rating", "recommend", "popular"]):
        # Get top-rated books
        top_books = loader.metadata_df.nlargest(limit, 'average_rating', keep='all')
        for _, row in top_books.iterrows():
            context_parts.append(loader.format_book_for_context(row))
    
    # Search strategy 4: General keyword search
    else:
        if keywords:
            # Search in title, author, description
            search_mask = pd.Series([False] * len(loader.metadata_df))
            for keyword in keywords:
                search_mask |= (
                    loader.metadata_df['title'].str.contains(keyword, case=False, na=False) |
                    loader.metadata_df['author_name'].str.contains(keyword, case=False, na=False) |
                    loader.metadata_df['description'].str.contains(keyword, case=False, na=False)
                )
            
            matching_books = loader.metadata_df[search_mask].head(limit)
            for _, row in matching_books.iterrows():
                context_parts.append(loader.format_book_for_context(row))
    
    # If no specific matches, provide sample of diverse books
    if len(context_parts) == 0:
        # Get diverse sample (different authors, categories)
        sample_books = loader.metadata_df.drop_duplicates(subset=['author_name'], keep='first').head(limit)
        for _, row in sample_books.iterrows():
            context_parts.append(loader.format_book_for_context(row))
    
    return "\n\n---\n\n".join(context_parts)


def main():
    """Main application function."""
    st.title("📚 Amazon Books Chatbot")
    st.markdown("Ask me anything about the Amazon Books dataset! I can help you find books, learn about authors, and get recommendations.")
    
    # Sidebar
    with st.sidebar:
        
        # Data info
        st.header("📊 Data Information")
        if st.session_state.data_loaded and st.session_state.data_loader:
            st.success("✅ Data loaded")
            loader = st.session_state.data_loader
            if loader.metadata_df is not None:
                st.metric("Books", len(loader.metadata_df))
            if loader.reviews_df is not None:
                st.metric("Reviews", len(loader.reviews_df))
        else:
            st.info("Data will be loaded when you start chatting")
        
        st.divider()
        
        # Clear conversation
        if st.button("🗑️ Clear Conversation"):
            st.session_state.messages = []
            st.rerun()
    
    # Initialize app
    initialize_app()
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask me about books, authors, or get recommendations..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        if st.session_state.data_loaded and st.session_state.llm_helper:
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    # Get relevant context
                    context = search_relevant_data(prompt, limit=10)
                    
                    # Prepare conversation history
                    conversation_history = [
                        {"role": msg["role"], "content": msg["content"]}
                        for msg in st.session_state.messages[:-1]
                    ]
                    
                    # Generate response
                    response = st.session_state.llm_helper.generate_response(
                        user_message=prompt,
                        context_data=context,
                        conversation_history=conversation_history
                    )
                    
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
        else:
            with st.chat_message("assistant"):
                if not st.session_state.data_loaded:
                    st.error("Data not loaded. Please wait for data to load.")
                elif not st.session_state.llm_helper:
                    st.error("LLM not initialized. Please check your API key.")


if __name__ == "__main__":
    main()

