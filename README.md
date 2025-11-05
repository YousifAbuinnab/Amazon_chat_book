# Amazon Books Chatbot 📚

An AI-powered chatbot application built with Streamlit and GPT-4o mini that provides intelligent book discovery and recommendations. The chatbot can answer questions about authors, search through 20,000+ books, provide ratings and reviews, and help users find their next great read using natural language queries.

## Features

- 🤖 **GPT-4o mini Integration**: Powered by OpenAI's GPT-4o mini for intelligent responses
- 📊 **Large Dataset Support**: Handles 20k+ books metadata and reviews
- 🔍 **Smart Search**: Finds relevant books based on user queries
- 💬 **Conversational Interface**: Natural language interaction with the chatbot
- 📝 **Author Information**: Get detailed information about authors and their books
- ⭐ **Ratings & Reviews**: Access book ratings and reviews data

## Prerequisites

- Python 3.10 or higher
- Poetry (for package management)
- OpenAI API key ([Get one here](https://platform.openai.com/api-keys))

## Installation

1. **Clone or navigate to the project directory**

2. **Install Poetry** (if not already installed):
   ```bash
   # On Windows (PowerShell)
   (Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | python -
   
   # Or use pip
   pip install poetry
   ```

3. **Install dependencies using Poetry**:
   ```bash
   poetry install
   ```

4. **Set up environment variables**:
   ```bash
   # Copy the example env file
   cp .env.example .env
   
   # Edit .env and add your OpenAI API key
   OPENAI_API_KEY=your_actual_api_key_here
   ```

## Usage

1. **Activate Poetry shell**:
   ```bash
   poetry shell
   ```

2. **Run the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

   Or if you prefer to run directly:
   ```bash
   poetry run streamlit run app.py
   ```

3. **Open your browser** to the URL shown in the terminal (usually `http://localhost:8501`)

4. **Start chatting!** Try asking:
   - "Tell me about books by [author name]"
   - "What are the best rated books in the dataset?"
   - "Find books about [topic]"
   - "Recommend me some books"
   - "What books are in the [category] category?"

## Project Structure

```
projectAI/
├── archive/
│   ├── amazon_books_metadata_sample_20k.csv
│   └── amazon_books_reviews_sample_20k.csv
├── amazon_books_chatbot/
│   ├── __init__.py
│   ├── data_loader.py      # Data loading and processing
│   └── llm_helper.py       # LLM integration and prompts
├── app.py                  # Main Streamlit application
├── pyproject.toml          # Poetry configuration
├── .env.example            # Environment variables template
└── README.md              # This file
```

## Data Files

The application expects two CSV files in the `archive/` directory:

- **amazon_books_metadata_sample_20k.csv**: Contains book metadata including:
  - Title, author, publisher, publication date
  - Categories, ratings, prices
  - Descriptions, ISBNs, and more

- **amazon_books_reviews_sample_20k.csv**: Contains book reviews including:
  - Ratings, review text, timestamps
  - User information, verified purchases

**Note**: The CSV files are large (>100MB) and are stored as `archive.zip` in this repository using Git LFS (Large File Storage). To use the application:

1. Clone the repository
2. Extract `archive.zip` to create the `archive/` directory with the CSV files
3. The application will automatically find the files in the `archive/` directory

## Configuration

### System Prompt

The chatbot uses an optimized system prompt that:
- Explains the available data structure
- Provides guidelines for answering questions
- Ensures accurate, data-driven responses
- Maintains a friendly, conversational tone

The prompt is defined in `amazon_books_chatbot/llm_helper.py` and can be customized if needed.

## Development

### Adding Dependencies

```bash
poetry add package_name
```

### Updating Dependencies

```bash
poetry update
```

### Running Tests

```bash
poetry run pytest
```

## Troubleshooting

1. **"OpenAI API key not found"**
   - Make sure you've created a `.env` file with your API key
   - Or enter it in the sidebar of the Streamlit app

2. **"Data not loaded"**
   - Check that the CSV files exist in the `archive/` directory
   - Verify the file paths are correct

3. **Slow performance**
   - The app loads data on first use, which may take time
   - Data is cached for subsequent interactions

## Author

**Yousif Abuinnab**
- Email: yousifabuinnab03@gmail.com

## License

This project is for educational purposes.

## Contributing

Feel free to submit issues or pull requests!

