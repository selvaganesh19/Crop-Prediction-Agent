# 🌾 Crop Prediction Agent with AgentLens Observability

A stateful AI Agent implementation that interfaces with the **selva1909/Crop-Prediction** Hugging Face Space using **LangChain** and **AgentLens** for full diagnostic tracing and observability.

This project is built to answer the diagnostic question: **"Why did my agent behave this way?"**

---

## ✨ Features

- **Gradio Client API Interface**: Programmatic integration with the remote crop prediction models on Hugging Face.
- **Stateful Memory Session**: Keeps session context alive (using a single `session_hash`) to connect crop identification images with follow-up farming chatbot dialogues.
- **AgentLens Instrumentation**: Implements local-first span tracking for:
  - Agent workflows (`trace_workflow`)
  - Agent executor reasoning steps (`trace_agent`)
  - Tool invocation arguments, outputs, and failures (`log_tool`)
- **Robust Mock Fallback**: Runs in validation/mock mode if no OpenAI API key is configured, allowing complete test execution without dependency failures.

---

## 📂 Project Structure

```
├── .agents/
│   └── AGENTS.md            # AgentLens Complete Guide (Workspace Customization)
├── crop_agent.py            # Main Agent codebase with built-in test run
├── gradio_app.py            # Local Gradio UI wrapper for manual testing
├── requirements.txt         # Package dependencies
├── .gitignore               # Ignored cache, secrets, and SQLite files
└── README.md                # This instructions file

```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment (Optional)
Create a `.env` file in the root directory:
```ini
OPENAI_API_KEY=your-openai-api-key
```
*Note: If no API key is supplied, the agent runs in simulated mock loop mode using the actual stateful tools to verify connection pipelines.*

### 3. Run and Validate the Agent
Start the execution:
```bash
python crop_agent.py
```
This runs an internal validation test using a sample image (`bus.png`) to verify the stateful API handshake with the remote Hugging Face space and writes the execution trace to your local AgentLens SQLite database.

### 4. View the Diagnostics Dashboard
Launch the local AgentLens dashboard to trace your agent's reasoning tree:
```bash
agentlens ui
```
Open **[http://127.0.0.1:7180](http://127.0.0.1:7180)** in your browser, select the `crop-prediction-agent` project, and explore:
- Execution latency, costs, and token usage.
- The step-by-step workflow span tree (`workflow` ➔ `agent` ➔ `tool`).
- Captured errors, decisions, and system prompts.

### 5. Run the Local Gradio UI (Manual Testing)
You can test the agent manually in your web browser by running the local Gradio interface:
```bash
python gradio_app.py
```
Open **[http://127.0.0.1:7860](http://127.0.0.1:7860)** in your browser to interact with the visual interface (upload images, run diagnostics, and chat with the advisor).

