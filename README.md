<div align="center">

# 🦜 LangChain Learning & AI Applications
### LLM fundamentals · Prompt engineering · Chains · Streamlit demos · API experiments

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" alt="LangChain" />
  <img src="https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white" alt="OpenAI" />
  <img src="https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/LLM_Development-Generative_AI-0B8F75?style=for-the-badge" alt="LLM development" />
</p>

**A hands-on LangChain project exploring language models, prompt templates, sequential chains, chat models, output parsing, and simple Streamlit applications.**

[Explore the concepts](#-what-this-repository-covers) · [Understand the apps](#-streamlit-applications) · [Run locally](#-getting-started)

</div>

---

## ✨ Project at a Glance

| 🧠 LLMs | 📝 Prompting | 🔗 Chains | 🖥️ Apps |
|:---:|:---:|:---:|:---:|
| OpenAI & Hugging Face | Prompt & few-shot templates | Sequential & LLM chains | Streamlit |

This repository is a collection of learning notebooks and small applications built while exploring **LangChain and large language model (LLM) integrations**.

It includes experiments with text-generation models, prompt construction, sequential workflows, chat-based interactions, custom output parsing, and a weather-related function-calling proof of concept. It also contains two Streamlit applications: a basic Q&A demo and a multi-step celebrity information workflow.

## 🧭 Table of Contents

- [What This Repository Covers](#-what-this-repository-covers)
- [Architecture Overview](#-architecture-overview)
- [LangChain Concepts](#-langchain-concepts)
- [Streamlit Applications](#-streamlit-applications)
- [Notebook Guide](#-notebook-guide)
- [Technology Stack](#-technology-stack)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Configuration & API Keys](#-configuration--api-keys)
- [Run the Applications](#-run-the-applications)
- [Security Warning](#-security-warning)
- [Compatibility Notes](#-compatibility-notes)
- [Future Improvements](#-future-improvements)

## 🧩 What This Repository Covers

The code is best understood as a **LangChain learning portfolio**, rather than one single end-to-end production application.

### Main learning areas

- Connecting LangChain to OpenAI language and chat models.
- Connecting to a Hugging Face-hosted model (`google/flan-t5-base`).
- Creating reusable prompts with `PromptTemplate`.
- Building few-shot prompts with `FewShotPromptTemplate`.
- Connecting prompts and models using `LLMChain`.
- Passing outputs between multiple steps using `SimpleSequentialChain` and `SequentialChain`.
- Working with chat message roles such as system, human, and AI.
- Parsing model output with a custom comma-separated output parser.
- Exploring OpenAI function calling with a weather lookup function.
- Building simple LLM-powered interfaces with Streamlit.

## 🏗️ Architecture Overview

The repository contains independent experiments and demos. The diagram below summarizes the major patterns present in the code.

```mermaid
flowchart TD
    U["🧑 User input"]
    subgraph Learning["📓 LangChain Learning Notebooks"]
        P["📝 PromptTemplate / FewShotPromptTemplate"]
        L["🤖 OpenAI or Hugging Face model"]
        C["🔗 LLMChain / SequentialChain"]
        O["🔤 Output Parser"]
        P --> L --> C --> O
    end

    subgraph Streamlit["🖥️ Streamlit Applications"]
        Q["💬 Q&A Demo"]
        S["🧑‍💼 Celebrity Search"]
        QL["OpenAI LLM"]
        SC["Three-step chain<br/>Person → DOB → Events"]
        Q --> QL
        S --> SC
    end

    subgraph Experiments["🧪 API Experiments"]
        F["🛠️ OpenAI function-calling prototype"]
        W["🌦️ External weather lookup API"]
        F --> W
    end

    U --> P
    U --> Q
    U --> S
    U --> F

    classDef user fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:2px
    classDef chain fill:#ede9fe,stroke:#7c3aed,color:#4c1d95,stroke-width:2px
    classDef app fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    classDef api fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:2px

    class U user
    class P,L,C,O chain
    class Q,S,QL,SC app
    class F,W api
```

## 🧠 LangChain Concepts

<details open>
<summary><strong>1 · Language model integrations</strong></summary>

The notebooks instantiate model integrations for:
- OpenAI text generation.
- OpenAI chat completions.
- Hugging Face Hub using the `google/flan-t5-base` repository.

They demonstrate how a prompt or user input is sent to a model and how generated text is returned.

</details>

<details>
<summary><strong>2 · Prompt templates</strong></summary>

`PromptTemplate` is used to define reusable prompts with named input variables. Examples in the notebooks include:
- Explaining a financial concept in simple language.
- Translating a sentence into a requested language.
- Asking for a country's capital.
- Generating information based on a supplied topic.

</details>

<details>
<summary><strong>3 · Few-shot prompting</strong></summary>

`FewShotPromptTemplate` combines example input/output pairs with instructions and a new input. The notebook demonstrates an antonym prompt using example pairs such as `happy → sad` and `tall → short`.

</details>

<details>
<summary><strong>4 · Chains and sequential workflows</strong></summary>

The notebooks demonstrate:
- `LLMChain` for connecting a prompt to a model.
- `SimpleSequentialChain` for passing one step's output to the next.
- `SequentialChain` for workflows with named intermediate and final outputs.

The celebrity demo in `main.py` is a practical three-step example.

</details>

<details>
<summary><strong>5 · Chat models and message roles</strong></summary>

The experiments use system and human messages to guide a chat model. One example configures a comedic assistant prompt and requests punchlines.

</details>

<details>
<summary><strong>6 · Custom output parsing</strong></summary>

A custom parser splits generated text into a comma-separated list. The notebook demonstrates how a chain can be composed from a prompt, a chat model, and an output parser.

</details>

<details>
<summary><strong>7 · OpenAI function-calling experiment</strong></summary>

`testopenapi.ipynb` includes a prototype tool/function schema for a weather lookup. The model is prompted with a weather question and can return a structured function-call request containing a location. The notebook also contains a request to an external weather places API.

This is an experimental notebook, not a complete production weather chatbot.

</details>

## 🖥️ Streamlit Applications

### 💬 1. Q&A Demo — `app.py`

A minimal Streamlit interface that:
1. Accepts a question through a text input.
2. Instantiates a LangChain OpenAI LLM.
3. Sends the question to the model.
4. Displays the response when the user clicks the button.

The model is created with `temperature=0.8`. This app is a simple direct LLM question-answering example; it does not implement retrieval-augmented generation or persistent chat memory.

### 🧑‍💼 2. Celebrity Search — `main.py`

A multi-step workflow that takes a name or topic and runs three LLM chains:

```mermaid
flowchart LR
    A["🔎 User enters a name"]
    B["Step 1<br/>Generate information<br/>about the person"]
    C["Step 2<br/>Ask for date of birth"]
    D["Step 3<br/>List five major world events<br/>around that date"]
    E["📋 Display chain outputs"]

    A --> B --> C --> D --> E

    classDef step fill:#ede9fe,stroke:#7c3aed,color:#4c1d95,stroke-width:2px
    classDef result fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    class B,C,D step
    class E result
```

It uses `PromptTemplate`, `LLMChain`, and `SequentialChain`, with named outputs:
- `person`
- `dob`
- `description`

The output is displayed in Streamlit. Results are model-generated and should be verified before being treated as factual.

## 📓 Notebook Guide

| Notebook | What it demonstrates |
|---|---|
| `langchain.ipynb` | OpenAI and Hugging Face model calls, prompt templates, LLM chains, sequential chains, chat models, and a custom output parser |
| `prompt.ipynb` | Prompt templates, concept explanations, translation prompts, and few-shot prompting |
| `Q&Achatbot.ipynb` | A small initial experiment instantiating a LangChain OpenAI LLM |
| `testopenapi.ipynb` | OpenAI API calls, function-calling schema, and a weather places API experiment |

## 🧰 Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application and notebook code |
| LangChain | LLM integrations, prompts, and chains |
| OpenAI API | Text generation and chat completion experiments |
| Hugging Face Hub | Hosted model experiment using FLAN-T5 |
| Streamlit | Interactive web interfaces |
| python-dotenv | Environment variable loading in the Q&A app |
| Requests | HTTP request to the weather API in the experiment notebook |
| Jupyter Notebook | Interactive learning and experimentation |

## 🗂️ Repository Structure

<details open>
<summary><strong>📁 Expand project files</strong></summary>

```text
minor-project-on-Langchain/
│
├── app.py                  # Streamlit Q&A demo
├── main.py                 # Celebrity search sequential-chain app
├── constants.py            # Legacy API key constants (remove secrets)
├── requirements.txt        # Project dependencies
│
├── Q&Achatbot.ipynb        # Basic Q&A model experiment
├── langchain.ipynb         # LangChain core concepts and chains
├── prompt.ipynb            # Prompt engineering and few-shot examples
├── testopenapi.ipynb       # OpenAI API and function-calling experiment
│
└── langchainQ-Achatbot/    # Git submodule entry (separate repository)
```

</details>

## 🚀 Getting Started

### Prerequisites

- Python environment compatible with the package versions you install.
- OpenAI API access for the OpenAI-backed demos and notebooks.
- Hugging Face access for the Hugging Face Hub experiment.
- Jupyter Notebook or JupyterLab for the notebooks.

### 1. Clone the repository

```bash
git clone https://github.com/bhaskar0402/minor-project-on-Langchain.git
cd minor-project-on-Langchain
```

The repository contains a Git submodule entry. To fetch it along with the main repository:

```bash
git submodule update --init --recursive
```

### 2. Create a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 🔐 Configuration & API Keys

Use environment variables rather than hard-coding credentials.

Create a `.env` file in the project root:

```dotenv
OPENAI_API_KEY=your_openai_api_key
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
```

For any external weather API experiment, configure its API key separately in an environment variable and read it from the environment in the notebook.

**Never commit `.env` files, API keys, or tokens.** The repository's current `constants.py` contains credential-like values, and `testopenapi.ipynb` contains a hard-coded external API key. Treat them as compromised: revoke/rotate the keys and remove them from the repository history. Do not simply delete them from the latest file and assume older commits are safe.

## ▶️ Run the Applications

### Run the Q&A demo

```bash
streamlit run app.py
```

### Run the Celebrity Search app

```bash
streamlit run main.py
```

### Run the notebooks

```bash
jupyter notebook
```

Then open the notebook you want to explore.

## ⚠️ Compatibility Notes

This repository uses older LangChain interfaces in several places, including `langchain.llms.OpenAI`, `LLMChain`, `.run()`, `.predict()`, and legacy imports. The saved notebook output itself shows deprecation warnings.

LangChain APIs have evolved. Depending on the versions installed, these examples may require migration to newer packages and interfaces, such as `langchain-openai`, `ChatOpenAI`, and runnable composition with `.invoke()`.

The repository's `requirements.txt` is minimal and does not pin package versions. For reliable reproduction:
- Create a fresh virtual environment.
- Pin versions after confirming a working set.
- Review current LangChain integration package names and model availability.
- Test each notebook and app independently.

## 🚧 Future Improvements

- Move all API keys to environment variables and remove secrets from Git history.
- Migrate deprecated LangChain classes and methods to current APIs.
- Add version-pinned dependencies and a `.env.example` with placeholder names only.
- Add error handling for API limits, missing keys, and network failures.
- Improve the Q&A app with chat history and a cleaner prompt/input flow.
- Add validation and factual-source checks to the celebrity workflow.
- Complete the weather function-calling loop by executing the requested tool and returning its result to the model.
- Add tests and clear instructions for each independent demo.

---

<div align="center">

**A hands-on exploration of LangChain, LLMs, prompt engineering, and AI application development.**

</div>
