Deep Cognitive Agent Framework
An Autonomous Multi-Agent State Machine built with LangGraph & Qwen 2.5
Most AI implementations rely on a single prompt-and-response loop. While that works for basic Q&A, it falls apart when you hand it a complex, multi-layered objective. A single LLM gets overwhelmed, skips steps, loses track of its memory, and can't double-check its own work.

This project solves that exact limitation. It is a fully operational, open-weights multi-agent framework that behaves like a collaborative software team. It takes a messy human prompt, builds a dynamic execution plan, delegates specialized tasks to dedicated sub-agents, writes and reads from a virtual workspace, and synthesizes everything into a polished final report.

[BRAIN]  System Architecture
Instead of a linear chain of code, this framework uses an event-driven State Machine managed by LangGraph. This ensures that memory is persistent and information flows smoothly without getting dropped or overwritten.

          [ START ]
              |
              ?
         +-----------+
         | Plan Node | <--------------+
         +-- ---+-----+                |
               |                      |
               ?                      |
        +-------------+               |
  +---> | Agent Node  |               |
  |     +-- ----+------+               |
  |            |                      | (Loopback for
  |            ?                      |  Next Task)
  |    [JUDGE]  Router Condition             |
  |            |                      |
  |            |- ? [tool_calls] --? +-+-------------+
  |            |                    | Process Tools |
  |            |                    +-- ----+--------+
  |            |                           |
  |            +?--------------------------+
  |
  +- ? [FINISH] --? +-----------------+
                   | Synthesize Node |
                   +-- ------+--------+
                            |
                            ?
                         [ END ]
The Workflow Lifecycle
The Planner (plan_node): Breaks down the overarching prompt into a dynamic, tracked list of granular actions.

The Coordinator (agent_node): The central nervous system. It reviews the plan and decides whether it needs to fetch web data, generate code, or wrap up.

The Router (router_condition): Evaluates the coordinator's intent. If the coordinator requests an external tool or sub-agent, the router shifts execution to the tool node.

The Synthesizer (synthesize_node): Gathers all file outputs, research data, and intermediate logs from the shared memory state and compiles them into the final presentation layer.

[TEAM]  The Agent Team
Every agent in this framework is powered by Qwen2.5-7B-Instruct running via Hugging Face's Serverless Inference API, providing robust tool-calling accuracy without steep infrastructure costs.

Supervisor Agent: Evaluates tasks, manages the master TODO checklist, and handles delegation.

Research Agent: A specialized persona optimized for extracting signal from noise using live web grounding.

Code Agent: A dedicated technical developer focused on writing clean, modular Python components.

[TOOLS] ? The Tool Belt
The system interacts with the physical world using an decoupled suite of tools:

Task Tracking: write_todos and update_todo_status allow the framework to change state dynamically based on progress.

Virtual Workspace: write_file, read_file, and ls give the agents a dedicated isolated sandbox (/workspace) to pass deliverables between each other.

Live Grounding: tavily_search connects the research agent directly to live web data to bypass model training cutoff dates.

[ROCKET]  Getting Started
1. Environment Setup
Create a .env file in the root of your project directory:

Code snippet
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token_here
TAVILY_API_KEY=your_tavily_key_here
2. Install Dependencies
Bash
pip install streamlit langchain langchain-community langgraph python-dotenv transformers torch bitsandbytes
3. Launch the App
Run the Streamlit frontend from the root directory:

Bash
streamlit run src/ui/streamlit_app.py
[CHART]  Proven Capabilities
To prove the robustness of the graph structure, the framework successfully executed the following multi-stage objective entirely from scratch:

Objective: Research 4-bit model quantization, explain the role of bitsandbytes and AWQ, save a structured theory file, write a Python implementation to load an opt-125m model using the library, save the script, read both files, and generate a synthesized markdown report.

The result: The graph completed all tool loops successfully, handled file writing dynamically, and compiled a comprehensive documentation summary without a single human intervention mid-run.