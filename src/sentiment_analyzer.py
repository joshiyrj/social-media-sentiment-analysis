"""
Social Media Sentiment Analysis
Author: Data Analyst Portfolio
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import re
from collections import Counter
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import warnings
warnings.filterwarnings('ignore')

class SentimentAnalyzer:
    def __init__(self):
        """Initialize Sentiment Analyzer"""
        self.data = None
        self.cleaned_data = None
        self.sentiment_scores = None
        
    def load_data(self, generate_sample=True):
        """Load or generate social media data"""
        if generate_sample:
            self.data = self._generate_sample_data()
        else:
            self.data = pd.read_csv('data/raw/social_media_data.csv')
        
        print(f"Loaded {len(self.data)} social media posts")
        return self.data
    
    def _generate_sample_data(self):
        """Generate sample social media data"""
        np.random.seed(42)
        
        positive_posts = [
            "Love this new product! Amazing features and great customer service! 😍",
            "Best purchase ever! Highly recommend this brand for quality products.",
            "Incredible experience with this company. Will definitely buy again!",
            "This is exactly what I was looking for. Perfect solution!",
            "Outstanding service and fast delivery. Very satisfied customer!"
        ]
        
        negative_posts = [
            "Terrible customer service. Never buying from this company again! 😠",
            "Worst product I've ever used. Complete waste of money.",
            "Disappointed with the quality. Not worth the price at all.",
            "Awful experience. The product broke after one week!",
            "Poor design and difficult to use. Would not recommend."
        ]
        
        neutral_posts = [
            "Just received my order. Will update with review later.",
            "New product launch from this company. Interesting features.",
            "Comparing different brands for this type of product.",
            "The product arrived on time. Testing it now.",
            "Interesting article about industry trends and developments."
        ]
        
        platforms = ['Twitter', 'Reddit', 'Instagram', 'News']
        brands = ['Apple', 'Samsung', 'Nike', 'Adidas', 'Tesla', 'Microsoft']
        
        data = []
        start_date = datetime(2024, 1, 1)
        
        # Generate positive posts
        for i, post in enumerate(positive_posts):
            data.append({
                'id': f'pos_{i}',
                'platform': np.random.choice(platforms),
                'text': post,
                'timestamp': start_date + timedelta(hours=i),
                'user_id': f'user_{np.random.randint(1000, 9999)}',
                'likes': np.random.randint(10, 500),
                'brand_mentioned': np.random.choice(brands),
                'sentiment': 'positive'
            })
        
        # Generate negative posts
        for i, post in enumerate(negative_posts):
            data.append({
                'id': f'neg_{i}',
                'platform': np.random.choice(platforms),
                'text': post,
                'timestamp': start_date + timedelta(hours=i+len(positive_posts)),
                'user_id': f'user_{np.random.randint(1000, 9999)}',
                'likes': np.random.randint(0, 50),
                'brand_mentioned': np.random.choice(brands),
                'sentiment': 'negative'
            })
        
        # Generate neutral posts
        for i, post in enumerate(neutral_posts):
            data.append({
                'id': f'neu_{i}',
                'platform': np.random.choice(platforms),
                'text': post,
                'timestamp': start_date + timedelta(hours=i+len(positive_posts)+len(negative_posts)),
                'user_id': f'user_{np.random.randint(1000, 9999)}',
                'likes': np.random.randint(0, 30),
                'brand_mentioned': np.random.choice(brands),
                'sentiment': 'neutral'
            })
        
        # Add random posts
        for i in range(30):
            sentiment = np.random.choice(['positive', 'negative', 'neutral'], p=[0.6, 0.2, 0.2])
            if sentiment == 'positive':
                text = f"Great experience with {np.random.choice(brands)}! Love the new features!"
            elif sentiment == 'negative':
                text = f"Disappointed with {np.random.choice(brands)}. Poor quality."
            else:
                text = f"Reviewing {np.random.choice(brands)} products. Interesting features."
            
            data.append({
                'id': f'rand_{i}',
                'platform': np.random.choice(platforms),
                'text': text,
                'timestamp': start_date + timedelta(hours=i+len(positive_posts)+len(negative_posts)+len(neutral_posts)),
                'user_id': f'user_{np.random.randint(1000, 9999)}',
                'likes': np.random.randint(0, 200),
                'brand_mentioned': np.random.choice(brands),
                'sentiment': sentiment
            })
        
        df = pd.DataFrame(data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    
    def clean_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs, mentions, hashtags
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove emojis and punctuation
        text = text.encode('ascii', 'ignore').decode('ascii')
        text = re.sub(r'[^\w\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def preprocess_data(self):
        """Preprocess all text data"""
        print("Cleaning and preprocessing text data...")
        
        self.cleaned_data = self.data.copy()
        self.cleaned_data['cleaned_text'] = self.cleaned_data['text'].apply(self.clean_text)
        self.cleaned_data = self.cleaned_data[self.cleaned_data['cleaned_text'].str.len() > 0]
        
        print(f"Preprocessed {len(self.cleaned_data)} posts")
        return self.cleaned_data
    
    def analyze_sentiment(self):
        """Perform sentiment analysis using multiple methods"""
        print("Performing sentiment analysis...")
        
        if self.cleaned_data is None:
            self.preprocess_data()
        
        sentiment_results = []
        vader_analyzer = SentimentIntensityAnalyzer()
        
        for idx, row in self.cleaned_data.iterrows():
            text = row['cleaned_text']
            
            # VADER sentiment analysis
            vader_scores = vader_analyzer.polarity_scores(text)
            
            # TextBlob sentiment analysis
            blob = TextBlob(text)
            blob_polarity = blob.sentiment.polarity
            blob_subjectivity = blob.sentiment.subjectivity
            
            # Combined score
            combined_score = (vader_scores['compound'] + blob_polarity) / 2
            
            # Classify sentiment
            if combined_score >= 0.05:
                predicted_sentiment = 'positive'
            elif combined_score <= -0.05:
                predicted_sentiment = 'negative'
            else:
                predicted_sentiment = 'neutral'
            
            sentiment_results.append({
                'id': row['id'],
                'text': row['text'],
                'platform': row['platform'],
                'timestamp': row['timestamp'],
                'brand_mentioned': row['brand_mentioned'],
                'vader_compound': vader_scores['compound'],
                'textblob_polarity': blob_polarity,
                'textblob_subjectivity': blob_subjectivity,
                'combined_score': combined_score,
                'predicted_sentiment': predicted_sentiment,
                'actual_sentiment': row['sentiment']
            })
        
        self.sentiment_scores = pd.DataFrame(sentiment_results)
        
        # Calculate accuracy
        accuracy = (self.sentiment_scores['predicted_sentiment'] == 
                   self.sentiment_scores['actual_sentiment']).mean()
        
        print(f"Sentiment analysis complete. Accuracy: {accuracy:.2%}")
        return self.sentiment_scores
    
    def extract_topics(self, n_topics=5):
        """Extract topics using LDA"""
        print(f"Extracting {n_topics} topics using LDA...")
        
        if self.sentiment_scores is None:
            self.analyze_sentiment()
        
        texts = self.cleaned_data['cleaned_text'].tolist()
        
        # Create TF-IDF vectorizer
        tfidf_vectorizer = TfidfVectorizer(
            max_features=500,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2
        )
        
        tfidf_matrix = tfidf_vectorizer.fit_transform(texts)
        
        # Apply LDA
        lda_model = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            max_iter=20
        )
        
        lda_output = lda_model.fit_transform(tfidf_matrix)
        feature_names = tfidf_vectorizer.get_feature_names_out()
        
        # Extract topics
        topics = []
        for topic_idx, topic in enumerate(lda_model.components_):
            top_words = [feature_names[i] for i in topic.argsort()[-8:]]
            topics.append({
                'topic_id': topic_idx,
                'top_words': top_words
            })
        
        return topics
    
    def analyze_brand_sentiment(self):
        """Analyze sentiment by brand"""
        print("Analyzing brand sentiment...")
        
        if self.sentiment_scores is None:
            self.analyze_sentiment()
        
        brand_analysis = self.sentiment_scores.groupby('brand_mentioned').agg({
            'combined_score': ['mean', 'count'],
            'predicted_sentiment': lambda x: (x == 'positive').sum() / len(x)
        }).round(3)
        
        brand_analysis.columns = ['avg_sentiment_score', 'mention_count', 'positive_ratio']
        brand_analysis = brand_analysis.sort_values('mention_count', ascending=False)
        
        return brand_analysis
    
    def create_visualizations(self, save_plots=True):
        """Create visualizations"""
        plt.style.use('seaborn-v0_8')
        
        if self.sentiment_scores is None:
            self.analyze_sentiment()
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Sentiment Distribution
        sentiment_counts = self.sentiment_scores['predicted_sentiment'].value_counts()
        colors = ['green', 'red', 'gray']
        axes[0, 0].pie(sentiment_counts.values, labels=sentiment_counts.index, 
                      autopct='%1.1f%%', colors=colors)
        axes[0, 0].set_title('Sentiment Distribution')
        
        # 2. Sentiment by Platform
        platform_sentiment = self.sentiment_scores.groupby('platform')['combined_score'].mean()
        platform_sentiment.plot(kind='bar', ax=axes[0, 1], color='skyblue')
        axes[0, 1].set_title('Average Sentiment by Platform')
        axes[0, 1].set_ylabel('Sentiment Score')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Brand Sentiment Analysis
        brand_analysis = self.analyze_brand_sentiment()
        top_brands = brand_analysis.head(6)
        axes[1, 0].barh(range(len(top_brands)), top_brands['avg_sentiment_score'])
        axes[1, 0].set_yticks(range(len(top_brands)))
        axes[1, 0].set_yticklabels(top_brands.index)
        axes[1, 0].set_title('Brand Sentiment Scores')
        axes[1, 0].set_xlabel('Average Sentiment Score')
        
        # 4. Sentiment Over Time
        self.sentiment_scores['date'] = pd.to_datetime(self.sentiment_scores['timestamp']).dt.date
        daily_sentiment = self.sentiment_scores.groupby('date')['combined_score'].mean()
        axes[1, 1].plot(daily_sentiment.index, daily_sentiment.values, marker='o')
        axes[1, 1].set_title('Sentiment Trend Over Time')
        axes[1, 1].set_xlabel('Date')
        axes[1, 1].set_ylabel('Average Sentiment Score')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig('results/sentiment_analysis.png', dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_insights_report(self):
        """Generate insights report"""
        if self.sentiment_scores is None:
            self.analyze_sentiment()
        
        total_posts = len(self.sentiment_scores)
        positive_posts = (self.sentiment_scores['predicted_sentiment'] == 'positive').sum()
        negative_posts = (self.sentiment_scores['predicted_sentiment'] == 'negative').sum()
        
        brand_analysis = self.analyze_brand_sentiment()
        topics = self.extract_topics()
        
        report = {
            'summary': {
                'total_posts': total_posts,
                'positive_posts': positive_posts,
                'negative_posts': negative_posts,
                'positive_ratio': positive_posts / total_posts,
                'negative_ratio': negative_posts / total_posts
            },
            'brand_analysis': brand_analysis.to_dict(),
            'topics': topics
        }
        
        return report
    
    def save_results(self, output_dir='results'):
        """Save analysis results"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        if self.sentiment_scores is not None:
            self.sentiment_scores.to_csv(f'{output_dir}/sentiment_scores.csv', index=False)
        
        brand_analysis = self.analyze_brand_sentiment()
        brand_analysis.to_csv(f'{output_dir}/brand_sentiment.csv')
        
        insights = self.generate_insights_report()
        import json
        with open(f'{output_dir}/insights_report.json', 'w') as f:
            json.dump(insights, f, indent=2, default=str)
        
        print(f"Results saved to {output_dir}/ directory")

def main():
    """Main function to run sentiment analysis"""
    print("Starting Social Media Sentiment Analysis")
    print("=" * 60)
    
    analyzer = SentimentAnalyzer()
    
    print("Loading social media data...")
    data = analyzer.load_data()
    
    print("Preprocessing data...")
    cleaned_data = analyzer.preprocess_data()
    
    print("Analyzing sentiment...")
    sentiment_scores = analyzer.analyze_sentiment()
    
    print("Analyzing brand sentiment...")
    brand_analysis = analyzer.analyze_brand_sentiment()
    
    print("Extracting topics...")
    topics = analyzer.extract_topics()
    
    print("Generating insights...")
    insights = analyzer.generate_insights_report()
    
    print(f"\nKey Insights:")
    print(f"- Total posts analyzed: {insights['summary']['total_posts']}")
    print(f"- Positive sentiment: {insights['summary']['positive_ratio']:.1%}")
    print(f"- Negative sentiment: {insights['summary']['negative_ratio']:.1%}")
    print(f"- Brands analyzed: {len(insights['brand_analysis'])}")
    print(f"- Topics extracted: {len(insights['topics'])}")
    
    print("\nCreating visualizations...")
    analyzer.create_visualizations()
    
    print("\nSaving results...")
    analyzer.save_results()
    
    print("\nSentiment analysis complete!")

if __name__ == "__main__":
    main()
