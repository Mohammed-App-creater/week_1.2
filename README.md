# Week 2: Financial News Analysis

## Overview
This project performs comprehensive Exploratory Data Analysis (EDA) on financial news data, focusing on publication patterns, publisher behavior, and content analysis using natural language processing techniques.

## Project Structure
```
├── .vscode/
│   └── settings.json          # VS Code configuration
├── .github/
│   └── workflows/
│       └── unittests.yml      # CI/CD pipeline for automated testing
├── .gitignore                 # Git ignore patterns
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── src/                       # Source code
│   └── __init__.py
├── notebooks/                 # Jupyter notebooks for analysis
│   ├── __init__.py
│   └── README.md
├── tests/                     # Unit tests
│   └── __init__.py
└── scripts/                   # Utility scripts
    ├── __init__.py
    └── README.md
```

## Setup Instructions

### 1. Clone the Repository
```bash
git clone <repository-url>
cd week_2
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLP Models (if using spaCy)
```bash
python -m spacy download en_core_web_sm
```

## Analysis Components

### 1. Descriptive Statistics
- Textual length analysis (headline length distribution)
- Article count per publisher
- Publication date trends and patterns

### 2. Text Analysis (Topic Modeling)
- Keyword extraction using NLP
- Topic identification (FDA approvals, price targets, etc.)
- Common phrase analysis

### 3. Time Series Analysis
- Publication frequency over time
- Spike detection related to market events
- Publishing time patterns for trading insights

### 4. Publisher Analysis
- Top contributing publishers
- News type differentiation by publisher
- Domain analysis from email addresses

## Usage

### Running Notebooks
```bash
jupyter notebook
```
Navigate to the `notebooks/` directory and open the analysis notebooks.

### Running Tests
```bash
pytest tests/
```

### Running with Coverage
```bash
pytest --cov=src tests/
```

## CI/CD
This project uses GitHub Actions for continuous integration. The pipeline automatically runs unit tests on every push and pull request.

## Contributing
1. Create a new branch for your feature: `git checkout -b feature-name`
2. Make your changes and commit with descriptive messages
3. Push to your branch: `git push origin feature-name`
4. Create a pull request

## Key Performance Indicators (KPIs)
- ✅ Dev Environment Setup
- ✅ Git Version Control
- ✅ CI/CD Pipeline
- 📊 Comprehensive EDA Analysis

## License
This project is part of the 10 Academy training program.

## Contact
For questions or feedback, please open an issue in the repository.
