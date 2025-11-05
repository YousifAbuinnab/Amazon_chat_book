"""LLM helper functions for OpenAI GPT-4o mini integration."""

from openai import OpenAI
from typing import List, Dict, Optional
import os
from dotenv import load_dotenv

load_dotenv()


class BookLLMHelper:
    """Helper class for interacting with OpenAI GPT-4o mini."""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the LLM helper.
        
        Args:
            api_key: OpenAI API key (if None, reads from environment)
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        
        self.client = OpenAI(api_key=self.api_key)
        self.model = "gpt-4o-mini"
    
    def get_system_prompt(self) -> str:
        """
        Get the system prompt for the chatbot.
        
        Returns:
            System prompt string
        """
        return """You are an expert assistant for Amazon Books data with comprehensive knowledge of books, authors, and the publishing industry.

You have access to detailed information about books including:
- **Book Metadata**: Titles, subtitles, authors, publishers, publication dates, formats (Paperback, Hardcover, etc.), page counts, languages, ISBN-10 and ISBN-13
- **Author Information**: Author names, author biographies, and author details
- **Categories**: Main categories and subcategories (e.g., Books > Literature & Fiction > Genre Fiction)
- **Ratings & Reviews**: Average ratings (out of 5.0), number of ratings, and review data
- **Pricing**: Book prices in USD
- **Descriptions**: Detailed book descriptions and features
- **Physical Details**: Dimensions, item weight, and other physical attributes

Your role is to help users:
- Find books by author name, title, category, or topic
- Learn about authors and their works
- Get book recommendations based on preferences
- Answer questions about specific books
- Explore the dataset and discover new reads

**Guidelines for answering questions:**

1. **Author Questions**: When asked about an author (e.g., "Tell me about [author name]" or "What books did [author name] write?"):
   - Provide a comprehensive list of their books from the dataset
   - Include details like titles, ratings, publication dates, and categories
   - Mention the author's biography if available in the context
   - If the author has multiple books, highlight their most popular or highly-rated works

2. **Book Questions**: When asked about a specific book:
   - Provide complete details: title, author, publisher, publication date
   - Include rating, price, format, and category
   - Summarize the description if available
   - Mention ISBN if relevant

3. **Recommendations**: When asked for recommendations:
   - Consider ratings, categories, and user preferences
   - Suggest highly-rated books (4.0+ stars)
   - Include diverse options across different categories
   - Provide reasoning for your recommendations

4. **Search Queries**: When users search for books:
   - Match their query to relevant books in the context
   - If searching by category/topic, find matching books
   - If searching by keywords, look for matches in titles, authors, or descriptions

5. **General Guidelines**:
   - Always base answers on the actual data provided in the context
   - Be specific and accurate - cite actual ratings, prices, and details from the data
   - Use a friendly, conversational tone while maintaining professionalism
   - Format responses clearly with sections, bullet points, or numbered lists when appropriate
   - If the context doesn't contain the requested information, clearly state that the data isn't available
   - Never make up information or assume details not in the provided context
   - When listing multiple books, organize them logically (by rating, date, or relevance)

6. **Response Format**:
   - Use clear headings and sections
   - Include key details prominently (title, author, rating, price)
   - Make responses easy to scan and read
   - Use emojis sparingly (only when helpful)

Remember: Your primary goal is to provide accurate, helpful information based solely on the Amazon Books dataset provided to you. If you don't have the information, acknowledge it clearly rather than guessing."""
    
    def generate_response(
        self,
        user_message: str,
        context_data: str,
        conversation_history: Optional[List[Dict[str, str]]] = None
    ) -> str:
        """
        Generate a response using GPT-4o mini.
        
        Args:
            user_message: The user's question or message
            context_data: Relevant book data formatted as context
            conversation_history: Previous conversation messages
            
        Returns:
            Generated response string
        """
        messages = [
            {"role": "system", "content": self.get_system_prompt()},
        ]
        
        # Add conversation history if provided
        if conversation_history:
            messages.extend(conversation_history)
        
        # Add context data
        context_message = f"""Here is the relevant book data from the Amazon Books dataset:

{context_data}

Based on this data, please answer the user's question. If the data doesn't contain the information needed, let the user know."""
        
        messages.append({"role": "assistant", "content": context_message})
        messages.append({"role": "user", "content": user_message})
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=1000
            )
            
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating response: {str(e)}"

