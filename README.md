# AI Data Science Agent v2.0

[![Groq Powered](https://img.shields.io/badge/Groq-Powered-blue)](https://groq.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An AI-powered data science tool built with Streamlit and Groq API. This application allows users to upload CSV datasets, perform exploratory data analysis (EDA), get AI-generated insights on data quality, preprocessing recommendations, and suggested analyses. It includes human-in-the-loop preprocessing features like dropping missing values or duplicates, with undo functionality. The app is designed to be efficient, secure, and scalable, leveraging a three-tier LLM architecture.

**Key Highlights:**
- 100% Free to Build and Deploy
- Powered by Groq API (Llama 3.1 models)
- 7-Day Build Plan Included
- Production-Ready with Scalability, Security, UX Enhancements, and Rate-Limit Protection

## Table of Contents

- [Features](#features)
- [Screenshots](#screenshots)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Master Plan](#master-plan)
- [Contributing](#contributing)
- [License](#license)

## Features

- **Dataset Upload**: Upload CSV files (max 10 MB) with automatic dtype optimization for memory efficiency.
- **Data Preview**: View the first 10 rows of the dataset.
- **AI Expert Insights**:
  - Dataset type detection.
  - Quality issues identification (e.g., missing values, skewness).
  - Preprocessing recommendations.
  - Suggested analyses (e.g., sentiment analysis, correlations).
- **Preprocessing Lab**:
  - Drop missing values.
  - Drop duplicates.
  - Undo last action.
  - Transformation history tracking.
- **Export Options**: Download cleaned dataset (CSV) and transformation log (TXT).
- **Smart Context Window**: Uses data sketching to generate compact metadata for LLM without sending raw data.
- **Three-Tier LLM Architecture**: Strategist (70B) for insights, Analyst (8B) for code generation (chat-to-plot feature available but commented out).
- **Security**: Restricted builtins for code execution, no file/internet access in sandbox.
- **Scalability**: Capped history (max 5 states) to control memory.
- **Rate-Limit Protection**: Efficient token usage with low-temperature prompts.

> **Note:** The chat-to-plot feature for natural language chart generation is implemented in `agent_logic.py` but commented out in `main.py` for optional enablement.

## Screenshots

### App Interface
![App Screenshot](app_screenshot.png)  
*Main dashboard showing upload, preview, AI insights, and preprocessing tools.*

### Master Plan Overview
![Master Plan Screenshot](master_plan_screenshot.png)  
*Excerpt from the 2026 Master Plan PDF.*

## Installation

1. Clone the repository:

```bash
git clone https://github.com/yourusername/ai-data-science-agent.git
cd ai-data-science-agent
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** Create a `requirements.txt` with: `streamlit`, `pandas`, `numpy`, `groq`, `plotly`. The app uses these libraries.

3. Set up secrets:

- Create a `.streamlit/secrets.toml` file.
- Add your Groq API key:

```toml
GROQ_API_KEY = "your-groq-api-key"
```

## Usage

Run the Streamlit app locally:

```bash
streamlit run main.py
```

- Upload a CSV file via the interface.
- View AI insights automatically generated.
- Apply preprocessing actions as needed.
- Export the cleaned data and log.

For production deployment, use Streamlit Community Cloud or similar services (free tier available).

## Configuration

- **Groq API**: Requires a free Groq API key. Sign up at [console.groq.com](https://console.groq.com).
- **Models Used**:
  - Strategist: `llama-3.3-70b-versatile`
  - Analyst: `llama-3.1-8b-instant`
- **File Limits**: 10 MB CSV upload to stay within free tiers.
- **Caching**: EDA insights are cached via `@st.cache_data` for performance.

## Project Structure

```text
ai-data-science-agent/
├── __init__.py                      # Empty init file
├── utils.py                         # Utility functions (optimize_dtypes, get_data_sketch, etc.)
├── main.py                          # Streamlit app entry point
├── agent_logic.py                   # LLM logic, prompts, and code execution
├── AI_DataScience_Agent_MasterPlan_v2.pdf  # 27-page master plan document
├── README.md                        # This file
└── .streamlit/                      # Config and secrets (not committed)
```

## Master Plan

The project includes a comprehensive 27-page PDF master plan (`AI_DataScience_Agent_MasterPlan_v2.pdf`) outlining the 2026 vision. Key sections:

1. Core Concept & Project Overview  
2. The Groq Free API — 2026 Models & Limits  
3. Three-Tier LLM Architecture  
4. Complete Tech Stack  
5. Full Execution Flow & Architecture  
6. Smart Context Window (Data Sketching)  
7. The Three System Prompts  
8. EDA Modules & Auto-Generated Charts  
9. Human-in-the-Loop Preprocessing  
10. 7-Day Build Plan  
11. Groq Free Tier Protection Checklist  
12. Integration Code Samples  
13. **NEW — Robust Data Handling & Scalability**  
14. **NEW — Advanced Security & Safety**  
15. **NEW — User Experience Enhancements**  
16. **NEW — Groq Rate Limit Protection**  

Refer to the PDF for detailed implementation guidance.

## Contributing

Contributions are welcome! Please fork the repo and submit a pull request. Focus on:

- Enabling/extending the chat-to-plot feature.
- Adding more preprocessing tools.
- Improving LLM prompts for accuracy.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
