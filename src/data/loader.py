"""
Data loader utility for sample data.
Provides functions to load and prepare data for testing.
"""

from pathlib import Path
from typing import list

from utils.logger import get_logger

logger = get_logger(__name__)


def load_sample_documents() -> dict[str, str]:
    """
    Load sample documents from the data directory.
    
    Returns:
        dict: Mapping of document names to content
    """
    data_dir = Path("./data")
    documents = {}
    
    if not data_dir.exists():
        logger.warning("Data directory not found")
        return documents
    
    # Look for text files
    for file_path in data_dir.glob("**/*.txt"):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            documents[file_path.name] = content
            logger.info(f"Loaded sample document: {file_path.name}")
        except Exception as e:
            logger.error(f"Failed to load {file_path.name}: {str(e)}")
    
    return documents


def create_sample_data() -> None:
    """Create sample data files for testing."""
    data_dir = Path("./data")
    data_dir.mkdir(exist_ok=True)
    
    # Sample document 1
    doc1_path = data_dir / "python_basics.txt"
    doc1_content = """Python is a high-level, interpreted programming language known for its simplicity and readability.
    
    Key Features:
    - Easy to Learn: Python has a simple syntax that resembles natural language, making it ideal for beginners.
    - Versatile: Used in web development, data science, AI, automation, and more.
    - Rich Libraries: Extensive standard library and third-party packages (NumPy, Pandas, Django, etc.).
    - Community: Large and active community with plenty of resources and support.
    
    Python is commonly used in:
    1. Web Development (Django, Flask)
    2. Data Analysis (Pandas, NumPy)
    3. Machine Learning (TensorFlow, scikit-learn)
    4. Automation (Scripts, bots)
    5. Scientific Computing
    """
    
    with open(doc1_path, 'w') as f:
        f.write(doc1_content)
    
    # Sample document 2
    doc2_path = data_dir / "machine_learning.txt"
    doc2_content = """Machine Learning (ML) is a subset of Artificial Intelligence that enables computers to learn from data.
    
    Main Concepts:
    
    Supervised Learning: Algorithm learns from labeled data. Examples include classification and regression.
    - Classification: Predicting categories (e.g., spam detection)
    - Regression: Predicting continuous values (e.g., house prices)
    
    Unsupervised Learning: Algorithm finds patterns in unlabeled data.
    - Clustering: Grouping similar data points (e.g., K-means)
    - Dimensionality Reduction: Reducing number of features
    
    Reinforcement Learning: Algorithm learns through interaction with an environment.
    
    Common Algorithms:
    - Decision Trees: Tree-based model for classification
    - Random Forest: Ensemble of decision trees
    - Support Vector Machine (SVM): Classification using hyperplanes
    - Neural Networks: Deep learning models inspired by the brain
    
    Applications:
    - Image Recognition
    - Natural Language Processing
    - Recommendation Systems
    - Fraud Detection
    - Autonomous Vehicles
    """
    
    with open(doc2_path, 'w') as f:
        f.write(doc2_content)
    
    # Sample document 3
    doc3_path = data_dir / "web_development.txt"
    doc3_content = """Web Development involves creating websites and web applications.
    
    Frontend Development:
    - HTML: Structure and content
    - CSS: Styling and layout
    - JavaScript: Interactivity and dynamic behavior
    - Popular frameworks: React, Vue, Angular
    
    Backend Development:
    - Server-side logic and database management
    - Popular languages: Python, JavaScript (Node.js), Java, C#
    - Frameworks: Django, Flask, Express, Spring
    
    Full Stack Development:
    - Working with both frontend and backend
    - Understanding the complete web development lifecycle
    
    Key Concepts:
    - REST APIs: Communication between client and server
    - Databases: SQL (PostgreSQL, MySQL) and NoSQL (MongoDB)
    - Authentication: User login and security
    - Deployment: Hosting applications on servers (AWS, Heroku, etc.)
    
    Best Practices:
    - Write clean, maintainable code
    - Use version control (Git)
    - Write tests
    - Optimize performance
    - Security best practices
    """
    
    with open(doc3_path, 'w') as f:
        f.write(doc3_content)
    
    logger.info(f"Created sample data files in {data_dir}")
