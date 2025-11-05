"""Data loading and processing module for Amazon Books CSV files."""

import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
import json


class BookDataLoader:
    """Load and process Amazon Books metadata and reviews data."""
    
    def __init__(self, metadata_path: str, reviews_path: str):
        """
        Initialize the data loader.
        
        Args:
            metadata_path: Path to the metadata CSV file
            reviews_path: Path to the reviews CSV file
        """
        self.metadata_path = Path(metadata_path)
        self.reviews_path = Path(reviews_path)
        self.metadata_df: Optional[pd.DataFrame] = None
        self.reviews_df: Optional[pd.DataFrame] = None
        
    def load_data(self) -> Dict[str, pd.DataFrame]:
        """
        Load both CSV files into DataFrames.
        
        Returns:
            Dictionary with 'metadata' and 'reviews' keys
        """
        print("Loading metadata...")
        self.metadata_df = pd.read_csv(self.metadata_path, low_memory=False)
        print(f"Loaded {len(self.metadata_df)} metadata records")
        
        print("Loading reviews...")
        self.reviews_df = pd.read_csv(self.reviews_path, low_memory=False)
        print(f"Loaded {len(self.reviews_df)} review records")
        
        return {
            'metadata': self.metadata_df,
            'reviews': self.reviews_df
        }
    
    def get_data_summary(self) -> str:
        """
        Get a summary of the loaded data for context.
        
        Returns:
            String summary of the data
        """
        if self.metadata_df is None or self.reviews_df is None:
            return "Data not loaded yet."
        
        summary = f"""
## Amazon Books Data Summary

### Metadata ({len(self.metadata_df)} books):
- Columns: {', '.join(self.metadata_df.columns.tolist()[:10])}...
- Unique authors: {self.metadata_df['author_name'].nunique() if 'author_name' in self.metadata_df.columns else 'N/A'}
- Unique categories: {self.metadata_df['main_category'].nunique() if 'main_category' in self.metadata_df.columns else 'N/A'}
- Average rating: {self.metadata_df['average_rating'].mean():.2f if 'average_rating' in self.metadata_df.columns else 'N/A'}
- Price range: ${self.metadata_df['price_numeric'].min():.2f} - ${self.metadata_df['price_numeric'].max():.2f} if 'price_numeric' in self.metadata_df.columns else 'N/A'

### Reviews ({len(self.reviews_df)} reviews):
- Columns: {', '.join(self.reviews_df.columns.tolist())}
- Average rating: {self.reviews_df['rating'].mean():.2f if 'rating' in self.reviews_df.columns else 'N/A'}
- Date range: {self.reviews_df['year'].min() if 'year' in self.reviews_df.columns else 'N/A'} - {self.reviews_df['year'].max() if 'year' in self.reviews_df.columns else 'N/A'}
"""
        return summary
    
    def search_books(
        self,
        author_name: Optional[str] = None,
        title: Optional[str] = None,
        category: Optional[str] = None,
        min_rating: Optional[float] = None,
        max_price: Optional[float] = None,
        limit: int = 10
    ) -> pd.DataFrame:
        """
        Search books based on various criteria.
        
        Args:
            author_name: Filter by author name (partial match)
            title: Filter by title (partial match)
            category: Filter by category
            min_rating: Minimum average rating
            max_price: Maximum price
            limit: Maximum number of results
            
        Returns:
            Filtered DataFrame
        """
        if self.metadata_df is None:
            return pd.DataFrame()
        
        df = self.metadata_df.copy()
        
        if author_name:
            df = df[df['author_name'].str.contains(author_name, case=False, na=False)]
        
        if title:
            df = df[df['title'].str.contains(title, case=False, na=False)]
        
        if category:
            df = df[
                df['main_category'].str.contains(category, case=False, na=False) |
                df['category_level_1_main'].str.contains(category, case=False, na=False)
            ]
        
        if min_rating is not None:
            df = df[df['average_rating'] >= min_rating]
        
        if max_price is not None:
            df = df[df['price_numeric'] <= max_price]
        
        return df.head(limit)
    
    def get_author_info(self, author_name: str, limit: int = 5) -> pd.DataFrame:
        """
        Get information about books by a specific author.
        
        Args:
            author_name: Name of the author
            limit: Maximum number of results
            
        Returns:
            DataFrame with author's books
        """
        if self.metadata_df is None:
            return pd.DataFrame()
        
        df = self.metadata_df[
            self.metadata_df['author_name'].str.contains(author_name, case=False, na=False)
        ].copy()
        
        return df.head(limit)
    
    def get_book_reviews(self, asin: str, limit: int = 10) -> pd.DataFrame:
        """
        Get reviews for a specific book.
        
        Args:
            asin: Book ASIN identifier
            limit: Maximum number of reviews
            
        Returns:
            DataFrame with reviews
        """
        if self.reviews_df is None:
            return pd.DataFrame()
        
        df = self.reviews_df[
            (self.reviews_df['asin'] == asin) | (self.reviews_df['parent_asin'] == asin)
        ].copy()
        
        return df.head(limit)
    
    def format_book_for_context(self, row: pd.Series) -> str:
        """
        Format a book row into a readable string for LLM context.
        
        Args:
            row: Pandas Series representing a book
            
        Returns:
            Formatted string
        """
        info_parts = []
        
        if pd.notna(row.get('title')):
            info_parts.append(f"Title: {row['title']}")
        
        if pd.notna(row.get('author_name')):
            info_parts.append(f"Author: {row['author_name']}")
        
        if pd.notna(row.get('author_about')):
            author_about = str(row['author_about'])[:300]  # Limit author info
            info_parts.append(f"About Author: {author_about}...")
        
        if pd.notna(row.get('publisher')):
            info_parts.append(f"Publisher: {row['publisher']}")
        
        if pd.notna(row.get('publisher_date')):
            info_parts.append(f"Published: {row['publisher_date']}")
        
        if pd.notna(row.get('average_rating')):
            rating_num = row.get('rating_number', 'N/A')
            info_parts.append(f"Rating: {row['average_rating']}/5.0 ({rating_num} ratings)")
        
        if pd.notna(row.get('price_numeric')):
            info_parts.append(f"Price: ${row['price_numeric']:.2f}")
        
        if pd.notna(row.get('format')):
            info_parts.append(f"Format: {row['format']}")
        
        if pd.notna(row.get('page_count')):
            info_parts.append(f"Pages: {int(row['page_count'])}")
        
        if pd.notna(row.get('language')):
            info_parts.append(f"Language: {row['language']}")
        
        if pd.notna(row.get('main_category')):
            category_path = f"{row['main_category']}"
            if pd.notna(row.get('category_level_1_main')):
                category_path += f" > {row['category_level_1_main']}"
            if pd.notna(row.get('category_level_2_sub')):
                category_path += f" > {row['category_level_2_sub']}"
            info_parts.append(f"Category: {category_path}")
        
        if pd.notna(row.get('description')):
            desc = str(row['description'])[:600]  # Limit description length
            # Clean up description (remove markdown-like brackets)
            desc = desc.replace('[', '').replace(']', '').replace("'", "'")
            info_parts.append(f"Description: {desc}...")
        
        if pd.notna(row.get('isbn_13')):
            info_parts.append(f"ISBN-13: {row['isbn_13']}")
        
        return "\n".join(info_parts)

